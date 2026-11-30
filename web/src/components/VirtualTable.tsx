import { useVirtualizer } from "@tanstack/react-virtual";
import { type ReactNode, useRef } from "react";

export type Column<T> = {
  key: string;
  header: string;
  width: string;
  render: (row: T) => ReactNode;
};

/**
 * Renders only the rows in view, so thousands of samples keep a constant DOM size.
 * Each row is a native button: focusable, activated with Enter/Space, and ArrowUp/ArrowDown move
 * the selection (scrolling the target row into view first, since it may not be rendered yet).
 */
export function VirtualTable<T>({
  rows,
  columns,
  rowKey,
  onSelect,
  selectedKey,
  height = 560,
  rowHeight = 34,
  label,
}: {
  rows: T[];
  columns: Column<T>[];
  rowKey: (row: T) => string;
  onSelect?: (row: T) => void;
  selectedKey?: string | null;
  height?: number;
  rowHeight?: number;
  label: string;
}) {
  const parent = useRef<HTMLDivElement>(null);
  const v = useVirtualizer({
    count: rows.length,
    getScrollElement: () => parent.current,
    estimateSize: () => rowHeight,
    overscan: 12,
  });
  const template = columns.map((c) => c.width).join(" ");

  const move = (from: number, delta: number) => {
    const next = Math.max(0, Math.min(rows.length - 1, from + delta));
    const row = rows[next];
    if (row === undefined || next === from) return;
    onSelect?.(row);
    v.scrollToIndex(next);
    requestAnimationFrame(() => {
      parent.current?.querySelector<HTMLButtonElement>(`[data-index="${next}"]`)?.focus();
    });
  };

  return (
    <section className="vtable" aria-label={label}>
      <div className="vhead" style={{ gridTemplateColumns: template }} aria-hidden="true">
        {columns.map((c) => (
          <div key={c.key} className="cell">
            {c.header}
          </div>
        ))}
      </div>
      <div ref={parent} className="vbody" style={{ height }} data-testid="vtable-body">
        <div style={{ height: v.getTotalSize(), position: "relative" }}>
          {v.getVirtualItems().map((item) => {
            const row = rows[item.index] as T;
            const key = rowKey(row);
            return (
              <button
                type="button"
                key={key}
                className="vrow"
                aria-pressed={key === selectedKey}
                data-row-key={key}
                data-index={item.index}
                style={{
                  gridTemplateColumns: template,
                  height: item.size,
                  transform: `translateY(${item.start}px)`,
                }}
                onClick={() => onSelect?.(row)}
                onKeyDown={(e) => {
                  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                    e.preventDefault();
                    move(item.index, e.key === "ArrowDown" ? 1 : -1);
                  }
                }}
              >
                {columns.map((c) => (
                  <span key={c.key} className="cell">
                    {c.render(row)}
                  </span>
                ))}
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
