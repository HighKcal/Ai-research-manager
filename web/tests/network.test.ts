import { it, expect } from "vitest";
import {
  currentRead,
  parseRoute,
  encodeRoute,
  snapshotPath,
} from "../src/network";

it("drops out-of-order reads and different generations but accepts updated derived views", () => {
  const read = { as_of_seq: 42, generation: "g1", server_time: 2 };
  expect(currentRead({ ...read, as_of_seq: 43 }, read, 43)).toBe(true);
  expect(currentRead(read, { ...read, as_of_seq: 43 }, 41)).toBe(false);
  expect(currentRead(read, read, 44)).toBe(false);
  expect(currentRead({ ...read, generation: "old" }, read, 42)).toBe(false);
});
it("retains only recognized route fields and opaque IDs", () => {
  const route = {
    page: "code" as const,
    project: "1".repeat(32),
    id: "2".repeat(32),
    history: true,
  };
  expect(parseRoute("#" + encodeRoute(route))).toEqual(route);
  expect(snapshotPath(route)).toContain("view=code");
  expect(parseRoute("#unknown/..").project).toBeUndefined();
});
