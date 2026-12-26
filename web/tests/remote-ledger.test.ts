import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Ledger, type Pending } from "../src/remote/ledger";
import { RemoteError } from "../src/remote/link";

const fns = vi.hoisted(() => ({
  vault: new Map<string, string>(),
  release: vi.fn(),
  credential: vi.fn(),
  storage: vi.fn(),
}));
vi.mock("../src/remote/link", () => ({
  uid: () => crypto.randomUUID().replaceAll("-", ""),
  RemoteError: class extends Error {
    status: number;
    fromPC: boolean;
    constructor(s: number, c: string, pc = false) {
      super(c);
      this.fromPC = pc;
      this.status = s;
    }
  },
  checkRelease: fns.release,
}));
vi.mock("../src/remote/identity", () => ({
  outstanding: async (device: string) => fns.vault.get(device),
  reserve: async (device: string, id: string) => {
    await fns.storage(device, id);
    if (fns.vault.has(device)) throw Error("pending");
    fns.vault.set(device, id);
  },
  resolveOp: async (device: string, id: string) => {
    if (fns.vault.get(device) === id) fns.vault.delete(device);
  },
  passkey: fns.credential,
}));
const device = "1".repeat(32);
const project_id = "2".repeat(32);
const original = "3".repeat(32);
const decision = { version: 3, decision: "accept", project_id };
const stop = { version: 2, project_id };
function session() {
  const controller = new AbortController();
  const request = vi.fn();
  const link = { request, serverTime: 1000 };
  const ledger = new Ledger(device, link, controller.signal);
  return { controller, request, ledger, link };
}
const receipt = (op_id: string, operation = "recorded") => ({
  op_id,
  operation,
  state: "ok",
});
beforeEach(() => {
  vi.stubGlobal("document", { hidden: false });
  vi.stubGlobal("navigator", { onLine: true });
  fns.vault.clear();
  vi.resetAllMocks();
  fns.credential.mockResolvedValue({ id: "credential" });
});
afterEach(() => vi.unstubAllGlobals());

it("freezes the exact input, confirms once, and sends only after the ID commits", async () => {
  const { ledger, request } = session();
  request
    .mockResolvedValueOnce({
      preview: { action: "review.decide", project_id },
      options: {},
      expires_at: 3000,
    })
    .mockResolvedValueOnce({ confirmation: "one-use", expires_at: 3000 })
    .mockImplementationOnce(async (_action, input) => {
      expect(fns.vault.get(device)).toEqual(input.op_id);
      expect(fns.storage).toHaveBeenCalledWith(device, input.op_id);
      return receipt(input.op_id);
    });
  const input = { ...decision };
  const start = ledger.begin("review.decide", input);
  input.decision = "decline";
  const pending = (await start) as Pending;
  expect(fns.storage).not.toHaveBeenCalled();
  expect(fns.credential).not.toHaveBeenCalled();
  const [a, b] = await Promise.allSettled([
    ledger.confirm(pending),
    ledger.confirm(pending),
  ]);
  expect(a.status).toBe("fulfilled");
  expect(b.status).toBe("rejected");
  expect(request.mock.calls.map((c) => c[0])).toEqual([
    "confirm.options",
    "confirm.finish",
    "review.decide",
  ]);
  const received = request.mock.calls[2];
  expect(received[1]).toEqual({ ...decision, op_id: pending.input.op_id });
  expect(received[2]).toBe("one-use");
  expect(fns.credential).toHaveBeenCalledTimes(1);
  await expect(ledger.confirm(pending)).rejects.toThrow("challenge_expired");
  expect(fns.vault.size).toBe(0);
});

it.each(["offline", "hidden", "release", "storage", "aborted"])(
  "blocks a write on %s",
  async (reason) => {
    const { ledger, request, controller } = session();
    if (reason === "offline") vi.stubGlobal("navigator", { onLine: false });
    if (reason === "hidden") vi.stubGlobal("document", { hidden: true });
    if (reason === "release")
      fns.release.mockRejectedValueOnce(
        new RemoteError(409, "release_changed"),
      );
    if (reason === "storage")
      fns.storage.mockRejectedValueOnce(new Error("storage"));
    if (reason === "aborted")
      fns.storage.mockImplementationOnce(() => controller.abort());
    await expect(ledger.begin("task.stop", stop)).rejects.toThrow();
    expect(request).not.toHaveBeenCalled();
  },
);

it.each(["expired", "discarded", "cancelled"])(
  "drops a %s confirmation",
  async (reason) => {
    const { ledger, request, link } = session();
    request.mockResolvedValueOnce({
      preview: { action: "task.start", project_id },
      options: {},
      expires_at: 1900,
    });
    const pending = (await ledger.begin("task.start", stop)) as Pending;
    if (reason === "expired") link.serverTime = 1900;
    if (reason === "discarded") ledger.discard();
    if (reason === "cancelled")
      fns.credential.mockRejectedValueOnce(
        new DOMException("cancel", "NotAllowedError"),
      );
    await expect(ledger.confirm(pending)).rejects.toThrow();
    expect(request).toHaveBeenCalledTimes(1);
    expect(fns.vault.size).toBe(0);
  },
);

it("resumes a lost response with only a receipt and never replays the instruction", async () => {
  const old = session();
  old.request.mockRejectedValueOnce(new RemoteError(503, "channel_closed"));
  await expect(old.ledger.begin("task.stop", stop)).rejects.toThrow(
    "channel_closed",
  );
  const id = fns.vault.get(device)!;
  expect(id).toMatch(/^[0-9a-f]{32}$/);
  const fresh = session();
  await expect(fresh.ledger.begin("task.stop", stop)).rejects.toThrow(
    "check_receipt",
  );
  fresh.request.mockResolvedValueOnce(receipt(id));
  expect(await fresh.ledger.recover()).toEqual({ receipt: receipt(id) });
  expect(fresh.request.mock.calls).toEqual([["operation.read", { op_id: id }]]);
  expect(fns.vault.size).toBe(0);
});

it.each(["wrong_source", "wrong_code", "timeout", "wrong_id"])(
  "requires an explicit PC miss before closing (%s)",
  async (reason) => {
    const { ledger, request } = session();
    fns.vault.set(device, original);
    if (reason === "wrong_id") request.mockResolvedValueOnce(receipt(device));
    else
      request.mockRejectedValueOnce(
        new RemoteError(
          reason === "timeout" ? 503 : 404,
          reason === "wrong_code" ? "not_found" : "not_recorded",
          reason !== "wrong_source",
        ),
      );
    await expect(ledger.recover()).rejects.toThrow();
    await expect(ledger.closeMissing(original)).rejects.toThrow(
      "read_original_first",
    );
    expect(request).toHaveBeenCalledTimes(1);
    expect(fns.vault.get(device)).toBe(original);
  },
);

it.each(["recorded", "closed", "lost"])(
  "retains the original ID over a close race (%s)",
  async (result) => {
    const { ledger, request } = session();
    fns.vault.set(device, original);
    request.mockRejectedValueOnce(new RemoteError(404, "not_recorded", true));
    expect(await ledger.recover()).toEqual({ missing: original });
    expect(request).toHaveBeenCalledTimes(1);
    request.mockImplementationOnce(async (action, input) => {
      expect(action).toBe("operation.close");
      expect(input.original_op_id).toBe(original);
      expect(input.op_id).not.toBe(original);
      expect(input.version).toBe(0);
      if (result === "lost") throw new RemoteError(503, "lost");
      return { ...receipt(input.op_id), original_op_id: original };
    });
    if (result === "lost") {
      await expect(ledger.closeMissing(original)).rejects.toThrow("lost");
      expect(fns.vault.get(device)).toBe(original);
      await expect(ledger.closeMissing(original)).rejects.toThrow(
        "read_original_first",
      );
      request.mockResolvedValueOnce(receipt(original, "closed"));
      await ledger.recover();
    } else {
      request.mockResolvedValueOnce(receipt(original, result));
      expect((await ledger.closeMissing(original)).operation).toBe(result);
    }
    expect(request).toHaveBeenLastCalledWith("operation.read", {
      op_id: original,
    });
    expect(fns.vault.size).toBe(0);
  },
);
