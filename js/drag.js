// Pieces can be dragged with mouse or finger. A click (or Enter) picks a piece up, a second click puts it down.
export function dragging(root, { places, drop }) {
  let held = null;
  const hold = p => { held?.classList.remove("held"); held = p; p?.classList.add("held"); };
  const placeAt = el => el?.closest?.(places);
  root.addEventListener("click", e => {
    const p = e.target.closest(".piece:not([aria-disabled])"), place = placeAt(e.target);
    if (held && held !== p && place) { const x = held; hold(null); drop(x, place); x.focus?.(); return; }
    hold(p && p !== held ? p : null);
  });
  root.addEventListener("keydown", e => {
    if ((e.key === "Enter" || e.key === " ") && e.target.matches(places)) { e.preventDefault(); e.target.click(); }
    if (e.key === "Escape") hold(null);
  });
  root.addEventListener("pointerdown", e => {
    const p = e.target.closest(".piece:not([aria-disabled])");
    if (!p || e.button) return;
    const r = p.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top;
    let ghost, over;
    const move = ev => {
      if (!ghost) {
        if (Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) < 6) return;
        hold(null);
        ghost = p.cloneNode(true); ghost.classList.add("ghost"); ghost.style.width = r.width + "px";
        document.body.append(ghost); p.classList.add("lift");
      }
      ghost.style.left = ev.clientX - dx + "px"; ghost.style.top = ev.clientY - dy + "px";
      const box = root.closest(".do"), b = box?.getBoundingClientRect();
      if (b && ev.clientY > b.bottom - 50) box.scrollBy(0, 12); else if (b && ev.clientY < b.top + 50) box.scrollBy(0, -12);
      const now = placeAt(document.elementFromPoint(ev.clientX, ev.clientY));
      if (now !== over) { over?.classList.remove("over"); over = root.contains(now) ? now : null; over?.classList.add("over"); }
    };
    const end = ev => {
      removeEventListener("pointermove", move); removeEventListener("pointerup", end); removeEventListener("pointercancel", end);
      if (!ghost) return;
      ghost.remove(); p.classList.remove("lift"); over?.classList.remove("over");
      addEventListener("click", x => { x.stopPropagation(); x.preventDefault(); }, { capture: true, once: true });
      setTimeout(() => dispatchEvent(new Event("click")), 0);
      if (over && ev.type === "pointerup") drop(p, over);
    };
    addEventListener("pointermove", move); addEventListener("pointerup", end); addEventListener("pointercancel", end);
  });
}
