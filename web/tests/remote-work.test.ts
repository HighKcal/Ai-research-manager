import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Link } from "../src/remote/link";
import { Work, type Me } from "../src/remote/work";

vi.mock("../src/remote/link", () => ({ RemoteError: class extends Error {} }));
vi.mock("../src/remote/identity", () => ({
  outstanding: async () => undefined,
}));

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("document", { hidden: false });
  vi.stubGlobal("navigator", { onLine: true });
  vi.stubGlobal("window", globalThis);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

async function open(idle = 60_000) {
  const session = {
    device_id: crypto.randomUUID(),
    role: "mobile",
    expires_at: 90_000,
    idle_until: idle,
  } as Me;
  const controller = new AbortController();
  const reads: string[] = [];
  const reconnect = vi.fn(() => controller.abort());
  const link = {
    checkpoint: { after: 0, generation: "1" },
    get serverTime() {
      return performance.now();
    },
    request: async (action: string) => {
      reads.push(action);
      switch (action) {
        case "session.me":
          return session;
        case "changes.read":
          return { reset: false, next: 1 };
        case "inbox.read":
          return { projects: [], rows: [], next: null };
        default:
          throw Error(action);
      }
    },
  } as unknown as Link;
  const work = new Work(link, session, controller.signal, reconnect, vi.fn());
  work.start();
  await vi.advanceTimersByTimeAsync(0);
  expect(work.current().data?.at.page).toBe("inbox");
  expect(reads.splice(0)).toEqual(["changes.read", "inbox.read"]);
  return { controller, work, reads, link, reconnect };
}
const refresh = ["session.me", "changes.read", "inbox.read"];

it("coalesces a stream of hints without starvation or repeated reads on each hint", async () => {
  const { reads, link, work, controller } = await open();
  for (let i = 0; i < 100; i++) {
    link.onchanged!(i + 1);
    await vi.advanceTimersByTimeAsync(100);
  }
  expect(reads).toEqual(Array(4).fill(refresh).flat());
  work.refresh();
  await vi.advanceTimersByTimeAsync(0);
  expect(reads).toEqual(Array(5).fill(refresh).flat());
  controller.abort();
  expect(link.onchanged).toBeUndefined();
  expect(work.current().data).toBeUndefined();
  await vi.advanceTimersByTimeAsync(100_000);
  expect(reads).toHaveLength(15);
});

it("checks the visible idle screen once at 45 seconds without extending the session", async () => {
  const { reads, reconnect, work } = await open();
  await vi.advanceTimersByTimeAsync(44_999);
  expect(reads).toEqual([]);
  await vi.advanceTimersByTimeAsync(1);
  expect(reads).toEqual(refresh);
  expect(reconnect).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(15_025);
  expect(reconnect).toHaveBeenCalledOnce();
  expect(work.current().data).toBeUndefined();
});

it("does not make a scheduled request while the window is hidden", async () => {
  const { reads, link, controller } = await open();
  link.onchanged!(1);
  vi.stubGlobal("document", { hidden: true });
  await vi.advanceTimersByTimeAsync(50_000);
  expect(reads).toEqual([]);
  controller.abort();
});
