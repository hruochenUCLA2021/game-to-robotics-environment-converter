// Optional companion for a local, trusted build of the pinned CDMX Eagle revision.
// Serialize the actual static cover query. No objects are added to the game.
export function collectCover(game, radius = 2400) {
  if (!game?.ready || typeof game.ground?.cover?.query !== "function") {
    throw new Error("Wait for the local scene to finish loading.");
  }
  if (!Number.isFinite(radius) || radius <= 0) {
    throw new Error("Expected a finite search radius greater than zero.");
  }
  const rows = game.ground.cover.query([], 0, 0, 0, radius, 500, 500);
  if (!rows.length) throw new Error("The source returned no static shapes.");
  return rows.map(shape => {
    const record = {};
    for (const [key, value] of Object.entries(shape)) {
      if (key === "stamp") continue;
      if (["number", "boolean", "string"].includes(typeof value) || key === "slopes") {
        record[key] = value;
      }
    }
    return record;
  });
}

export async function saveCover(game = globalThis.game) {
  const rows = collectCover(game);
  const text = rows.map(r => JSON.stringify(r) + "\n").join("");
  const stream = new Blob([text]).stream().pipeThrough(new CompressionStream("gzip"));
  const data = await new Response(stream).blob();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(data);
  link.download = "colliders.jsonl.gz";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  return { shapes: rows.length, bytes: data.size };
}
