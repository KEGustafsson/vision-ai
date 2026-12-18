// Pure helpers for the operator's object-type selection (detectClasses). No
// SignalK dependency so they are trivially unit-testable.
//
// Mirrors vision-service app/detector/classmap.py (VESSEL_SUBTYPES,
// expand_labels): the container filters on the same expansion, so the plugin's
// own filter must agree or targets the container surfaces would be dropped here.

/**
 * Vessel subtypes that some models emit in place of the generic "vessel"
 * (archipelago: boat/sailboat/ship; marine-surveillance: boat/sailboat/
 * speedboat/warship next to its own "vessel"). Selecting "vessel" means ANY
 * vessel, so it admits these too — otherwise a model that never emits the
 * literal "vessel" would have every boat dropped, starving collision and
 * dark-target alerting. "kayak" is deliberately absent: it is its own type.
 */
export const VESSEL_SUBTYPES: readonly string[] = ['boat', 'sailboat', 'ship', 'speedboat', 'warship'];

/**
 * The labels a selection admits, or null for "all" (an empty selection — a
 * safe default that never blacks out detection). "vessel" also admits every
 * VESSEL_SUBTYPES label; any other label, subtypes included, matches exactly.
 */
export function expandLabels(selected: readonly string[]): Set<string> | null {
  if (selected.length === 0) return null;
  const allowed = new Set(selected);
  if (allowed.has('vessel')) for (const l of VESSEL_SUBTYPES) allowed.add(l);
  return allowed;
}

/** Whether a detection label passes an expandLabels() result (null => all). */
export function labelAllowed(allowed: Set<string> | null, label: string): boolean {
  return allowed === null || allowed.has(label);
}

/**
 * Selected labels the active model can never produce. "vessel" counts as
 * producible when the model emits "vessel" or any vessel subtype.
 */
export function unproducibleLabels(
  selected: readonly string[],
  modelLabels: readonly string[]
): string[] {
  const producible = (l: string): boolean =>
    modelLabels.includes(l) ||
    (l === 'vessel' && VESSEL_SUBTYPES.some((s) => modelLabels.includes(s)));
  return selected.filter((l) => !producible(l));
}
