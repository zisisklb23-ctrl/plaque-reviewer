/* Branching undo tree, and the authoritative correction-operation log.

   THE OP LOG LIVES HERE, ON PURPOSE.

   These used to be two structures: a UndoTree for the picture, and a separate
   App.state.ops array for what got sent to the server. Undo rewound the mask
   but left the op array untouched, so the server replayed the operation the
   operator had just undone — the saved mask silently disagreed with the screen,
   and the burden percentage jumped on save. Any design where "what I see" and
   "what I save" are maintained separately will drift the moment they can be
   edited independently.

   So: every node carries BOTH the pixel diff (to redraw the mask) and the
   correction op that produced it (to send to the server). The op log for the
   current state is exactly the ops on the path from the root to the current
   node — see opsToCurrent(). Undo, redo, and jumping to an arbitrary node all
   move `current`, and the op log follows automatically. It cannot drift.

   Nodes store diffs (changed pixel indices + previous values), not full mask
   copies: a 1024x1024 mask is 1 MB, so a few hundred full copies would be
   hundreds of MB. A diff is proportional to the edit.

   Undo walks to the parent; a fresh edit after an undo creates a new branch
   rather than discarding the redo path.
*/
const UndoTree = (() => {
  let nodes = [];   // {id, parent, children[], label, diff, op}
  let current = 0;  // id of the active node

  /** Start a new history.
   *
   *  `rootOp` is the operation that produced the base mask itself, if any. A
   *  committed sensitivity change is exactly this: the server's replay
   *  re-segments from scratch on `threshold_adjust` and stacks later edits on
   *  the result, so the threshold op must sit at the ROOT of the tree, never in
   *  the middle. Recording it mid-log was a real defect — a saved log ending in
   *  `threshold_adjust` discarded every manual edit before it on replay.
   */
  function reset(label, rootOp) {
    nodes = [{
      id: 0, parent: null, children: [],
      label: label || 'segmented',
      diff: null,
      op: rootOp || null,
    }];
    current = 0;
    render();
  }

  /** Record a transition from the current mask state to `after`.
   *
   *  `op` is the correction operation the server will replay to reproduce this
   *  exact change. Passing it is mandatory for real edits; only the root may
   *  have a null op.
   */
  function push(before, after, label, op) {
    const idx = [];
    for (let i = 0; i < after.length; i++) if (before[i] !== after[i]) idx.push(i);
    if (idx.length === 0) return null;  // no-op edits must not pollute history

    const prev = new Uint8Array(idx.length);
    for (let j = 0; j < idx.length; j++) prev[j] = before[idx[j]];

    const node = {
      id: nodes.length,
      parent: current,
      children: [],
      label: label || 'edit',
      diff: { idx: Int32Array.from(idx), prev },
      op: op || null,
    };
    nodes.push(node);
    nodes[current].children.push(node.id);
    current = node.id;
    render();
    return node;
  }

  /** Ops from the root to the current node, in application order.
   *
   *  This IS the correction log. It is derived, never stored separately, so an
   *  undo cannot leave a stale operation behind. */
  function opsToCurrent() {
    const ops = [];
    for (const id of pathTo(current)) {
      const op = nodes[id].op;
      if (op) ops.push(...(Array.isArray(op) ? op : [op]));
    }
    return ops;
  }

  const canUndo = () => !!(nodes[current] && nodes[current].parent !== null);
  const canRedo = () => !!(nodes[current] && nodes[current].children.length);

  /** Undo: revert this node's diff and move to its parent. */
  function undo(mask) {
    const node = nodes[current];
    if (!node || node.parent === null) return false;
    const { idx, prev } = node.diff;
    for (let j = 0; j < idx.length; j++) mask[idx[j]] = prev[j];
    current = node.parent;
    render();
    return true;
  }

  /** Redo along the most recently created child branch. */
  function redo(mask) {
    const kids = nodes[current].children;
    if (!kids.length) return false;
    const child = nodes[kids[kids.length - 1]];
    const { idx, prev } = child.diff;
    // The diff stores previous values; re-applying flips them back to "after".
    for (let j = 0; j < idx.length; j++) mask[idx[j]] = prev[j] ? 0 : 1;
    current = child.id;
    render();
    return true;
  }

  /** Path of node ids from the root to `id`. */
  function pathTo(id) {
    const path = [];
    let cursor = id;
    while (cursor !== null && cursor !== undefined) {
      path.push(cursor);
      cursor = nodes[cursor].parent;
    }
    return path.reverse();
  }

  /** Rebuild an arbitrary state by replaying from the base mask. */
  function restore(id, baseMask) {
    const mask = Uint8Array.from(baseMask);
    for (const nid of pathTo(id)) {
      const node = nodes[nid];
      if (!node.diff) continue;
      const { idx, prev } = node.diff;
      for (let j = 0; j < idx.length; j++) mask[idx[j]] = prev[j] ? 0 : 1;
    }
    current = id;
    render();
    return mask;
  }

  function depth(id) {
    let d = 0, cursor = nodes[id].parent;
    while (cursor !== null) { d++; cursor = nodes[cursor].parent; }
    return d;
  }

  function render() {
    const host = document.getElementById('undo-tree');
    if (!host) return;
    // Rows are rebuilt; keep keyboard focus in the list if it was there.
    const hadFocus = host.contains(document.activeElement);
    host.innerHTML = '';
    nodes.forEach(n => {
      const row = document.createElement('div');
      row.className = 'undo-node' + (n.id === current ? ' active' : '');
      row.style.paddingLeft = (4 + depth(n.id) * 10) + 'px';
      const changed = n.diff ? n.diff.idx.length : 0;
      row.innerHTML = `<span class="msg"></span>
                       <span class="v">${changed ? changed.toLocaleString('en-US') + ' px' : ''}</span>`;
      row.querySelector('.msg').textContent = n.label;
      row.title = 'Restore this state';
      row.tabIndex = 0;
      row.setAttribute('role', 'button');
      if (n.id === current) row.setAttribute('aria-current', 'step');
      const restoreIt = () => { if (typeof App !== 'undefined') App.restoreUndoNode(n.id); };
      row.addEventListener('click', restoreIt);
      row.addEventListener('keydown', e => {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault();
        restoreIt();
      });
      host.appendChild(row);
    });
    // Keep the active node in view as history grows past the panel height.
    const active = host.querySelector('.undo-node.active');
    if (active && active.scrollIntoView) {
      active.scrollIntoView({ block: 'nearest' });
    }
    if (hadFocus && active) active.focus();
  }

  return {
    reset, push, undo, redo, restore, render, opsToCurrent, canUndo, canRedo,
    get current() { return current; },
  };
})();
