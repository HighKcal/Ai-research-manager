import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { expect, it, vi } from "vitest";
import { workerSource } from "../scripts/worker-source";

const template = readFileSync("scripts/worker.js", "utf8");
const remoteWorker = workerSource(template, true);

it("keeps the private route policy out of the remote worker and vice versa", () => {
  const pc = workerSource(template, false);
  expect(pc).toContain("사설망 연결 후");
  expect(pc).not.toContain("airmOfflineAttempt");
  expect(remoteWorker).toContain("원격 연결 후");
  expect(remoteWorker).not.toContain("사설망 연결 후");
  expect(remoteWorker).not.toContain("airmRecheck");
  expect(
    workerSource(
      template.replace("let loading=false;", "let localOnly=false;"),
      true,
    ),
  ).toBe(remoteWorker);
  for (const worker of [pc, remoteWorker]) {
    expect(worker).toContain("integrity: integrity[path]");
    expect(worker).toContain('event.data?.type!=="airm.notice"');
    expect(worker).not.toContain("AIRM recovery boundary");
  }
});

it("cannot silently build the wrong app when the recovery slot changes", () => {
  for (const broken of [
    template + template,
    template.replace("AIRM recovery boundary", "invalid"),
    template.replace("사설망 연결 후", ""),
  ]) {
    for (const remote of [true, false])
      expect(() => workerSource(broken, remote)).toThrow();
  }
});

it("recovers a missed online event with a bounded series of GET reloads only", async () => {
  const result = runInNewContext(remoteWorker + "\noffline()", {
    self: { addEventListener: () => {} },
    crypto,
    Response,
  }) as Response;
  expect(result.status).toBe(503);
  expect(result.headers.get("cache-control")).toBe("no-store");
  const script = (await result.text()).match(
    /<script nonce="[a-f0-9]+">([\s\S]*?)<\/script>/,
  )?.[1];
  expect(script).toBeTruthy();
  const history = {
    state: null as unknown,
    replaceState(state: unknown) {
      this.state = state;
    },
  };
  const reload = vi.fn();
  for (let attempt = 0; attempt <= 6; attempt++) {
    const timer = vi.fn();
    const on = vi.fn();
    const document = {
      hidden: false,
      querySelector: () => ({ addEventListener: on }),
      addEventListener: on,
    };
    const navigator = { onLine: true, serviceWorker: { addEventListener: on } };
    runInNewContext(script!, {
      history,
      document,
      navigator,
      crypto,
      location: { reload },
      setTimeout: timer,
      window: { addEventListener: on },
    });
    if (attempt === 6) {
      expect(timer).not.toHaveBeenCalled();
      on.mock.calls.find(([name]) => name === "online")![1]();
      expect(reload).toHaveBeenCalledTimes(6);
      on.mock.calls.find(([name]) => name === "click")![1]();
      expect(reload).toHaveBeenCalledTimes(7);
      continue;
    }
    const [[retry, ms]] = timer.mock.calls;
    const expected = Math.min(30000, 1000 * 2 ** attempt);
    expect(ms).toBeGreaterThanOrEqual(expected);
    expect(ms).toBeLessThanOrEqual(expected + 500);
    document.hidden = true;
    retry();
    document.hidden = false;
    navigator.onLine = false;
    retry();
    expect(reload).toHaveBeenCalledTimes(attempt);
    navigator.onLine = true;
    retry();
    retry();
    expect(history.state).toEqual({ airmOfflineAttempt: attempt + 1 });
    expect(reload).toHaveBeenCalledTimes(attempt + 1);
  }
});
