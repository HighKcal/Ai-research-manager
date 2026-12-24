import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { expect, it, vi } from "vitest";
import { parseRoute } from "../src/network";

function worker(existing = false) {
  const handlers = new Map<string, (e: object) => void>();
  const win = {
    url: "https://airm.invalid/#tasks",
    postMessage: vi.fn(),
    focus: vi.fn(),
  };
  const showNotification = vi.fn().mockResolvedValue(undefined);
  const openWindow = vi.fn().mockResolvedValue(undefined);
  const self = {
    location: { origin: "https://airm.invalid" },
    registration: { showNotification },
    clients: { matchAll: async () => (existing ? [win] : []), openWindow },
    addEventListener: (type: string, cb: (e: object) => void) =>
      handlers.set(type, cb),
  };
  const fetch = vi.fn();
  runInNewContext(readFileSync("scripts/worker.js", "utf8"), {
    self,
    URL,
    immutable: ["/assets/file-12345678.js"],
    fetch,
  });
  async function fire(type: string, body: object) {
    let done: Promise<unknown> | undefined;
    handlers.get(type)!({
      ...body,
      waitUntil: (p: Promise<unknown>) => {
        done = p;
      },
    });
    await done;
  }
  return { handlers, win, showNotification, openWindow, fire, fetch };
}
it.each([null, "/malicious", "https://other.invalid", "a".repeat(32)])(
  "shows a generic notice and opens only a fixed route for %s",
  async (ref) => {
    const { fire, showNotification, openWindow, fetch } = worker();
    await fire("push", {
      data: {
        json: () => ({
          ref,
          body: "research details",
          link: "https://other.invalid",
        }),
      },
    });
    expect(showNotification).toHaveBeenCalledOnce();
    const payload = showNotification.mock.calls[0][1];
    expect(payload.actions).toBeUndefined();
    expect(JSON.stringify(payload)).not.toContain("research details");
    const close = vi.fn();
    await fire("notificationclick", {
      notification: { data: payload.data, close },
    });
    expect(close).toHaveBeenCalledOnce();
    const dest = new URL(openWindow.mock.calls[0][0]);
    expect(dest.origin).toBe("https://airm.invalid");
    expect(dest.pathname).toBe("/");
    expect(parseRoute(dest.hash)).toEqual(
      ref?.length === 32
        ? { page: "inbox", notice: ref }
        : { page: "inbox", history: false },
    );
    expect(fetch).not.toHaveBeenCalled();
  },
);
it("forwards to a controlled window and never makes API requests", async () => {
  const { fire, openWindow, win, fetch, handlers } = worker(true);
  const ref = "2".repeat(32);
  await fire("notificationclick", {
    notification: { data: { ref }, close: vi.fn() },
  });
  expect(win.postMessage).toHaveBeenCalledWith({ type: "airm.notice", ref });
  expect(win.focus).toHaveBeenCalledOnce();
  expect(openWindow).not.toHaveBeenCalled();
  expect(fetch).not.toHaveBeenCalled();
  expect(handlers.has("sync")).toBe(false);
  for (const [method, url] of [
    ["GET", "/api/v1/snapshot"],
    ["GET", "/assets/file-12345678.js?x=auth"],
    ["GET", "/api/v1/runs/id/log"],
    ["POST", "/api/v1/requests/id/decisions"],
  ]) {
    const respondWith = vi.fn();
    handlers.get("fetch")!({
      request: { method, url: "https://airm.invalid" + url },
      respondWith,
    });
    expect(respondWith).not.toHaveBeenCalled();
  }
});

it.each(["focus", "postMessage"] as const)(
  "opens the same read-only route when the window vanishes on %s",
  async (action) => {
    const { fire, win, openWindow, fetch } = worker(true);
    const ref = "a".repeat(32);
    if (action === "focus")
      win.focus.mockRejectedValueOnce(new Error("window gone"));
    else
      win.postMessage.mockImplementationOnce(() => {
        throw new Error("window gone");
      });
    await fire("notificationclick", {
      notification: { data: { ref }, close: vi.fn() },
    });
    expect(openWindow).toHaveBeenCalledExactlyOnceWith(
      "https://airm.invalid/#notice//" + ref,
    );
    expect(fetch).not.toHaveBeenCalled();
  },
);
