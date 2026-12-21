#!/bin/sh
# Container entrypoint for BOTH DeepStream images (Dockerfile.deepstream on
# JetPack 6 / DeepStream 7.1, Dockerfile.deepstream.xavier on JetPack 5 /
# DeepStream 6.3).
#
# Compose bind-mounts the host's deepstream/ over the image's copy so the built
# TensorRT engine persists across recreates and models can be swapped without a
# rebuild. That mount also SHADOWS the default COCO ONNX baked into the image —
# and the *.onnx is gitignored, so a fresh clone's host deepstream/ has none.
# The image therefore stages a second copy outside the mount (deepstream-default/)
# and this script seeds it in on first run, which is what makes
# `docker compose ... up -d --build` work from a clean clone in ONE command.
#
# It is deliberately a committed file rather than a Dockerfile heredoc: heredocs
# need the BuildKit dockerfile 1.4+ frontend, which the JetPack 5 boxes' older
# Docker does not have.
set -eu
# Paths are overridable only so tests can run this script on a scratch tree.
ds_dir=${VISION_DS_DIR:-/opt/vision-service/deepstream}
image_dir=${VISION_DS_IMAGE_DIR:-/opt/vision-service/deepstream-image}
seed=${VISION_DS_SEED:-/opt/vision-service/deepstream-default/yolo11n_ds.onnx}
dest=$ds_dir/yolo11n_ds.onnx

# Release deployments (deploy/docker-compose.deepstream*.yml) keep deepstream/
# in a named Docker volume, which Docker fills from the image only while it is
# empty. After an image update the volume would still hold the previous image's
# ONNX, pgie configs and labels, and nvinfer would quietly rebuild an engine
# from that old ONNX rather than fail. Those compose files therefore set
# VISION_DS_SYNC_FROM_IMAGE=1: when the image's build identity differs from the
# one recorded in the volume, the image's own files are copied back in and
# every engine in the volume removed, so the new image runs what it shipped
# with. Other files the user added (another model's ONNX) are kept, but their
# engines go too: nvinfer rebuilds them on first use. Source builds, which
# bind-mount the git checkout's deepstream/, never set it: their files belong
# to the checkout.
#
# The archipelago model is the exception. The image ships one, but the
# operator may have copied another over it (their own training, or the 640
# export on a Xavier), and an image update must not silently swap a model out
# from under them. .<name>.shipped therefore lists the sha256 of every
# archipelago*.onnx an image has installed here, one per line, and a refresh
# replaces the volume's copy only when it is missing, identical to the image's,
# or listed there. Any other file is the operator's and is kept (its engine
# still goes with the rest, and is rebuilt from it). The new hash is listed
# BEFORE the file is replaced, so a refresh interrupted at any point leaves a
# model whose hash is listed, and the next refresh, with whatever image, still
# treats it as an image's rather than the operator's. The image also ships its
# own record in deepstream/, so a volume Docker fills from it starts with one.
# That record lists every model a release has shipped, not just the image's
# own, and is consulted as well as the volume's: a copy identical to an
# image's whose listing in the volume failed is still recognised by the next
# image, rather than kept for good as the operator's.
#
# Installing it is the one part of a refresh that may fail without stopping the
# start: the selected model may be another (COCO), which must not be kept from
# starting because the volume has no room for an unused one. It is tried on
# every start rather than only on a refresh, so a failed copy is retried; until
# it succeeds the model is named in VISION_DS_STALE_ENGINES (see below), so the
# volume's older copy never runs in place of the image's.
#
# sync_model returns non-zero when it could not install the image's copy, and
# then leaves the volume's copy as it was.
list_shipped() {
    { { cat "$shipped" 2>/dev/null || true; printf '%s\n' "$new"; } | sort -u > "$shipped.tmp" &&
        mv -f "$shipped.tmp" "$shipped"; } || { rm -f "$shipped.tmp"; return 1; }
}
sync_model() {
    src=$1
    name=$2
    target="$ds_dir/$name"
    shipped="$ds_dir/.$name.shipped"
    new=$(sha256sum "$src") || return 1
    new=${new%% *}
    if [ -e "$target" ]; then
        if ! cur=$(sha256sum "$target"); then
            # Neither replaced (it may be the operator's) nor trusted (it may be
            # an older image's): the caller names it, so only it is refused.
            echo "deepstream-entrypoint: kept $name: cannot hash it to tell" \
                 "whether an image shipped it" >&2
            return 1
        fi
        cur=${cur%% *}
        if [ "$cur" = "$new" ]; then
            # Already the image's: only make sure it is listed as one.
            grep -qx "$new" "$shipped" 2>/dev/null || list_shipped ||
                echo "deepstream-entrypoint: cannot list $name in" \
                     ".$name.shipped (tried again next start)" >&2
            return 0
        fi
        if ! grep -qx "$cur" "$shipped" 2>/dev/null &&
           ! grep -qx "$cur" "$image_dir/.$name.shipped" 2>/dev/null; then
            [ -n "$refreshed" ] && echo "deepstream-entrypoint: kept your $name" \
                 "(not one an image shipped); the image's copy is $src"
            return 0
        fi
    fi
    # Install only with room to spare: as much again as the model stays free
    # after the copy, for the records, identity and engines the selected model
    # (COCO included) still has to write this start, or after a rollback. An
    # unreadable free count does not block the install.
    need=$(( $(wc -c < "$src") / 512 + 1 ))         # twice the size, in KiB
    free=$(df -Pk "$ds_dir" 2>/dev/null | awk 'NR == 2 { print $4 }') || free=""
    case "$free" in
        ''|*[!0-9]*) ;;
        *) if [ "$free" -lt "$need" ]; then
               echo "deepstream-entrypoint: not installing $name: ${free} KiB free," \
                    "it needs ${need} KiB (its size again kept free)" >&2
               return 1
           fi ;;
    esac
    list_shipped || return 1
    { cp "$src" "$target.tmp" && mv -f "$target.tmp" "$target"; } ||
        { rm -f "$target.tmp"; return 1; }
}

refreshed=""
if [ "${VISION_DS_SYNC_FROM_IMAGE:-0}" = "1" ] && [ -f "$image_dir/.image-id" ]; then
    # Staging files a killed start left behind (one model copy is tens of MB):
    # this container is the volume's only writer, so none is in use now, and
    # on a full volume they could take the room the refresh below needs.
    # Only the identity's is fail-fast: a model's staging file that will not go
    # is left for sync_model, which then refuses just that model, never COCO.
    rm -f "$ds_dir/.image-id.tmp"
    for stage in "$ds_dir"/archipelago*.onnx.tmp "$ds_dir"/.archipelago*.onnx.shipped.tmp; do
        # an unmatched glob (a dangling link is not one: it must go too, or a
        # later write through it would land outside the volume)
        [ -e "$stage" ] || [ -L "$stage" ] || continue
        rm -f "$stage" || echo "deepstream-entrypoint: cannot remove" \
            "$(basename "$stage") (is the volume read-only?); left in place" >&2
    done
    want=$(cat "$image_dir/.image-id")
    have=$(cat "$ds_dir/.image-id" 2>/dev/null || true)
    if [ "$want" != "$have" ]; then
        # Fail fast (set -e) rather than start on a half-refreshed directory
        # (but for archipelago*.onnx: see sync_model).
        # The volume's identity goes first and the new one is written last,
        # through a rename, so a refresh that is interrupted or fails part way
        # leaves no identity behind and simply runs again on the next start.
        rm -f "$ds_dir/.image-id" "$ds_dir/.image-id.tmp"
        rm -f "$ds_dir"/*.engine
        for f in "$image_dir"/* "$image_dir"/.[!.]*; do
            [ -e "$f" ] || continue                  # an unmatched glob
            name=$(basename "$f")
            [ "$name" = ".image-id" ] && continue
            case "$name" in
                archipelago*.onnx)
                    continue ;;                      # installed below
                .*.shipped)
                    # The image's own record: sync_model adds its hash to the
                    # volume's, which must keep the history of every image.
                    continue ;;
            esac
            cp -R "$f" "$ds_dir"/
        done
        cp "$image_dir/.image-id" "$ds_dir/.image-id.tmp"
        mv -f "$ds_dir/.image-id.tmp" "$ds_dir/.image-id"
        echo "deepstream-entrypoint: refreshed $ds_dir from the image" \
             "(image ${want}, volume had ${have:-none}); old engines removed"
        refreshed=1
    fi
fi

if [ ! -f "$dest" ] && [ -f "$seed" ]; then
    if cp "$seed" "$dest" 2>/dev/null; then
        echo "deepstream-entrypoint: seeded default ONNX -> $dest"
    else
        # FAIL FAST, do not warn-and-continue. The seed is only attempted when
        # the destination is missing, so reaching here means the mount has no
        # model AND we cannot write one. Every pgie config resolves its
        # onnx-file inside this directory, so nvinfer would fail at pipeline
        # start and the service would come up with NO DETECTOR — the exact
        # fail-open a safety-relevant sensor must not have. Better to exit
        # non-zero: compose restarts the container and the reason stays at the
        # top of `docker logs` instead of scrolling past as a warning.
        echo "deepstream-entrypoint: ERROR cannot write $dest and no model is" \
             "present there. nvinfer would start without a model." >&2
        echo "deepstream-entrypoint: fix with" \
             "vision-service/scripts/fix_host_permissions.sh (grants UID 10001" \
             "write access to the bind-mounted deepstream/ and models/ dirs)," \
             "or place the ONNX in deepstream/ yourself." >&2
        exit 1
    fi
fi
# nvinfer caches each model's TensorRT engine beside its ONNX
# (<model>.onnx_b2_gpu0_fp16.engine) and reuses it whenever it exists, so an
# ONNX replaced under the same name (a newly trained model copied in) would
# keep running the OLD detector. Each engine is therefore tied to its ONNX's
# sha256, recorded in .<model>.onnx.sha256: when the ONNX differs, its engines
# are removed and nvinfer rebuilds them from the new file. Without a record
# yet (the first start with this check), only engines older than their ONNX
# are removed, so an engine built from the file already there is kept.
#
# A model whose ONNX cannot be hashed, whose stale engine cannot be removed,
# or whose outdated record cannot be replaced is not a reason to stop here: it may not be the selected one, and
# an unused model must not keep the selected one from starting. It is named in
# VISION_DS_STALE_ENGINES instead (its record left as it was, so the next
# start tries again), and the pipeline refuses to start only if that model is
# the selected one, rather than run an engine that may not match its ONNX.
check_engines() {
    onnx=$1
    name=$(basename "$onnx")
    record="$ds_dir/.$name.sha256"
    if ! sum=$(sha256sum "$onnx"); then
        echo "deepstream-entrypoint: cannot hash $name; its engine is not" \
             "trusted this start" >&2
        stale="$stale $name"
        return 0
    fi
    sum=${sum%% *}
    # A record that is there but cannot be read (or is empty) counts as an
    # older record, never as none: it may name another ONNX.
    prior=0
    have=""
    if [ -e "$record" ] || [ -L "$record" ]; then
        prior=1
        have=$(cat "$record" 2>/dev/null) || have=""
    fi
    [ -n "$have" ] && [ "$have" = "$sum" ] && return 0
    kept=0
    for engine in "$ds_dir/$name"_b*.engine; do
        [ -e "$engine" ] || continue                 # an unmatched glob
        if [ "$prior" = 1 ] || [ "$onnx" -nt "$engine" ]; then
            if rm -f "$engine" && [ ! -e "$engine" ]; then
                echo "deepstream-entrypoint: removed $(basename "$engine"): built" \
                     "from another $name; nvinfer rebuilds it (minutes)"
            else
                echo "deepstream-entrypoint: cannot remove $(basename "$engine")," \
                     "built from another $name; that model will not start until it" \
                     "is removed" >&2
                kept=1
            fi
        fi
    done
    if [ "$kept" = 1 ]; then
        stale="$stale $name"
        return 0
    fi
    # An engine nvinfer builds now must be tied to THIS ONNX. A record left
    # naming the previous ONNX would let that one, copied back later, run this
    # engine, so an older record that cannot be replaced stops this model too,
    # like an engine that cannot be removed. With no record at all there is
    # nothing to misuse: the check stays on file times, as before records
    # existed, and a folder the container cannot write (a read-only checkout
    # with a working engine) keeps its model running.
    rm -f "$record.tmp" 2>/dev/null || true
    if ! { printf '%s\n' "$sum" > "$record.tmp" && mv -f "$record.tmp" "$record"; }; then
        if [ "$prior" = 1 ]; then
            echo "deepstream-entrypoint: cannot record $record, which still names" \
                 "another $name; $name will not start until it can" >&2
            stale="$stale $name"
        else
            echo "deepstream-entrypoint: cannot record $record; the engine check" \
                 "for $name stays on file times" >&2
        fi
    fi
}

# Every model's engines and record first, then the image's archipelago models:
# a model installed below can then never take the room another model's record
# update needs (COCO's, say, when the image brought a new COCO ONNX).
stale=""
for onnx in "$ds_dir"/*.onnx; do
    [ -f "$onnx" ] || continue
    check_engines "$onnx"
done

if [ "${VISION_DS_SYNC_FROM_IMAGE:-0}" = "1" ] && [ -f "$image_dir/.image-id" ]; then
    for f in "$image_dir"/archipelago*.onnx; do
        [ -e "$f" ] || continue                      # an unmatched glob
        name=$(basename "$f")
        if sync_model "$f" "$name"; then
            # The file there now may not be the one checked above (a copy
            # installed just now): check it again, and let that decide.
            kept_stale=""
            for s in $stale; do [ "$s" = "$name" ] || kept_stale="$kept_stale $s"; done
            stale=$kept_stale
            check_engines "$ds_dir/$name"
        else
            echo "deepstream-entrypoint: cannot refresh $name from the image" \
                 "(is the volume full or read-only?); $name will not start" \
                 "until it can, and the next start tries again. Other models" \
                 "start as usual." >&2
            stale="$stale $name"
        fi
    done
fi
VISION_DS_STALE_ENGINES=${stale# }
export VISION_DS_STALE_ENGINES
exec "$@"
