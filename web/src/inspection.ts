import type { Review, Workspace } from "./types";

// Compare with the closest sibling, even when unrelated paths share the request.
// Keep the complete path intact, including multibyte characters and the extension.
export function splitPath(path: string, siblings: string[]) {
  const chars = Array.from(path);
  let common = 0;
  for (const other of siblings) {
    if (path === other) continue;
    const parts = Array.from(other);
    let i = 0;
    while (i < chars.length && chars[i] === parts[i]) i++;
    common = Math.max(common, i);
  }
  let pivot =
    common || Array.from(path.slice(0, path.lastIndexOf("/") + 1)).length;
  if (pivot === chars.length) pivot = Math.max(0, pivot - 1);
  return [chars.slice(0, pivot).join(""), chars.slice(pivot).join("")];
}

// Keep terminal LF and unchanged context. Odd segments contain the differences.
// Trim shared ends before aligning the middle by longest common subsequence.
export function changedRange(before: string, after: string) {
  const a = before.match(/[^\n]*\n|[^\n]+$/g) ?? [];
  const b = after.match(/[^\n]*\n|[^\n]+$/g) ?? [];
  const length = Math.min(a.length, b.length);
  let start = 0,
    end = 0;
  while (start < length && a[start] === b[start]) start++;
  while (
    start + end < length &&
    a[a.length - 1 - end] === b[b.length - 1 - end]
  )
    end++;
  const m = a.length - start - end;
  const n = b.length - start - end;
  // Bound both table size and DOM nodes for a large change. Always show the
  // complete original text and explicitly label any coarser highlighting.
  const rangeOnly = m * n > 250_000;
  const left = new Uint8Array(m),
    right = new Uint8Array(n);
  if (m && n && !rangeOnly) {
    const stride = n + 1;
    const scores = new Uint32Array((m + 1) * stride);
    for (let i = m - 1; i >= 0; i--) {
      for (let j = n - 1; j >= 0; j--) {
        const k = i * stride + j;
        scores[k] =
          a[start + i] === b[start + j]
            ? 1 + scores[k + stride + 1]
            : Math.max(scores[k + stride], scores[k + 1]);
      }
    }
    let i = 0,
      j = 0;
    while (i < m && j < n) {
      const k = i * stride + j;
      if (a[start + i] === b[start + j]) {
        left[i++] = 1;
        right[j++] = 1;
      } else if (scores[k + stride] >= scores[k + 1]) i++;
      else j++;
    }
  }
  const segments = (lines: string[], matched: Uint8Array) => {
    const parts = [lines.slice(0, start).join("")];
    let i = 0;
    while (i < matched.length) {
      const first = i;
      while (i < matched.length && !matched[i]) i++;
      parts.push(lines.slice(start + first, start + i).join(""));
      const common = i;
      while (matched[i]) i++;
      parts.push(lines.slice(start + common, start + i).join(""));
    }
    parts[parts.length - 1] += lines.slice(lines.length - end).join("");
    return parts;
  };
  return { before: segments(a, left), after: segments(b, right), rangeOnly };
}

export function completeFiles(
  r: Pick<Review, "kind" | "can_accept" | "target">,
) {
  const t = r.target,
    files = t?.files;
  if (
    r.kind !== "file" ||
    r.can_accept !== 1 ||
    t?.blocked ||
    t?.scope !== "once" ||
    t.policy !==
      (t.account === "simulation"
        ? "simulation-read-only-v1"
        : "codex-isolated-v1") ||
    !Array.isArray(files) ||
    !files.length ||
    !Array.isArray(t.changes) ||
    files.length !== t.changes.length
  )
    return false;
  const paths = new Set<string>();
  return files.every((file, i) => {
    const change = t.changes?.[i];
    if (!file?.path || !change?.path || paths.has(file.path)) return false;
    paths.add(file.path);
    const path = change.path.startsWith("/")
      ? change.path
      : t.cwd + "/" + change.path;
    return (
      path === file.path &&
      file.name &&
      file.path === "/work/" + file.name &&
      (change.kind?.type === "update"
        ? !!file.before_hash
        : change.kind?.type === "add" && file.before_hash === null) &&
      !!file.after_hash &&
      typeof file.before === "string" &&
      typeof file.after === "string" &&
      file.before !== file.after
    );
  });
}

// Polling may update the record while the reader is inspecting it. A change of
// scope, version or content requires an explicit reload before any new response.
export function sameReview(a: Review, b: Review) {
  return (
    a.generation === b.generation &&
    a.request_id === b.request_id &&
    a.epoch === b.epoch &&
    a.version === b.version &&
    a.control_version === b.control_version &&
    a.target_hash === b.target_hash &&
    a.instruction === b.instruction &&
    a.kind === b.kind &&
    a.can_accept === b.can_accept &&
    a.expires_at === b.expires_at &&
    JSON.stringify(a.target) === JSON.stringify(b.target)
  );
}

export function currentTarget(w: Workspace, r: Review) {
  const t = r.target;
  const { conversations, tasks } = w.snap;
  const project =
    w.snap.project ??
    w.snap.projects.find((p) => p.project_id === r.project_id);
  const c = conversations.find((x) => x.conversation_id === r.conversation_id);
  const task = tasks.find((x) => x.task_id === r.task_id);
  return !!(
    t &&
    r.request_id &&
    r.item_id &&
    Number.isSafeInteger(r.version) &&
    Number.isSafeInteger(r.control_version) &&
    Number.isFinite(r.expires_at) &&
    r.target_hash &&
    r.epoch &&
    t.account &&
    t.cwd &&
    t.thread_id &&
    t.turn_id &&
    t.scope_hash &&
    w.route.id === r.request_id &&
    (!w.route.project || w.route.project === r.project_id) &&
    project?.project_id === r.project_id &&
    project.state === "active" &&
    project.scope_hash === t.scope_hash &&
    t.epoch === r.epoch &&
    t.task_id === r.task_id &&
    t.conversation_id === r.conversation_id &&
    t.project_id === r.project_id &&
    t.item_id === r.item_id &&
    t.scope === "once" &&
    c?.project_id === r.project_id &&
    c.epoch === r.epoch &&
    c.thread_id === t.thread_id &&
    c.account === t.account &&
    c.cwd === t.cwd &&
    c.state === "active" &&
    task?.conversation_id === c.conversation_id &&
    task.turn_id === t.turn_id &&
    task.project_id === r.project_id &&
    task.control_version === r.control_version &&
    task.state === "running"
  );
}
