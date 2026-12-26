import { expect, it } from "vitest";
import {
  argumentText,
  commandPreview,
  gpuStart,
  gpuWarning,
  initialCondition,
  literalText,
  limits,
  missingArguments,
  parameterChoices,
  removeCondition,
  resourceSummary,
  runVram,
  signed,
} from "../src/conditions";
import type { Project } from "../src/types";

it("keeps distinct arguments readable after HTML collapses whitespace", () => {
  const values = [
    "",
    " ",
    "a  b",
    "a b",
    "a\nb",
    "a\tb",
    1,
    "1",
    "a\u00a0b",
    "a\\nb",
    'a"b',
    "a\u200bb",
    "a\\u0020\\u0020b",
  ];
  const visible = values.map((v) => literalText(v).trim().replace(/\s+/g, " "));
  expect(new Set(visible).size).toBe(values.length);
  expect(visible.map((label) => JSON.parse(label))).toEqual(values);
  const args = ["a b", "a  b", "a\nb", "", "  "];
  expect(JSON.parse(literalText(args).replace(/\s+/g, " "))).toEqual(args);
});

const p = {
  form_version: 1,
  arguments: { scale: ["1", "2"], depth: ["3", "4"] },
  spec: { entry: "task.py", parameters: { scale: [1, 2], depth: [3, 4] } },
} as unknown as Project;

it("uses the registered argv independent of the native option label", () => {
  const values = ["train", "probe", 1, "1", "two\nlines", " "];
  const argv = ["train", "probe", "1.0", "1", "two\nlines", " "];
  const project = {
    ...p,
    spec: { ...p.spec, parameters: { mode: values } },
    arguments: { mode: argv },
  };
  expect(values.map((value) => argumentText(project, "mode", value))).toEqual(
    argv,
  );
});

it("preserves the typed values of the preset learning-rate controls", () => {
  const lr = ["0.01", "0.05"];
  for (const training of ["cpu", "cuda"] as const) {
    const preset = {
      ...p,
      spec: { ...p.spec, training, parameters: { lr } },
      arguments: { lr },
    };
    const [select] = parameterChoices(preset);
    expect(select.values).toEqual(['"0.01"', '"0.05"']);
    expect(lr.map((rate) => argumentText(preset, "lr", rate))).toEqual(lr);
  }
});

it("allows a research seed and literal argv without imposing a demo limit", () => {
  const f = {
    arguments: ["--scale={scale}", "{depth}", "{note}", "{seed}", "$HOME", ""],
    defaults: { note: "new test" },
    seed: "9223372036854775807",
    sharing: "available" as const,
    venv: true,
    editable_arguments: true,
    inputs: [],
    exclusive: false,
    timeout_s: null,
    memory_limit_mib: null,
    vram_limit_mib: null,
    min_vram_mib: null,
  };
  const project = {
    ...p,
    spec: {
      ...p.spec,
      research: f,
      gpu_uuid: "gpu",
      min_vram_mib: 0,
      research_environment: {
        python: "/runtime/python",
        versions: {},
        site_hash: "hash",
        file_count: 1,
      },
    },
  } as Project;
  const modes = ["train", "probe", "a b", "a\nb"];
  const [control] = parameterChoices({
    ...project,
    spec: { ...project.spec, parameters: { mode: modes } },
    arguments: { mode: modes },
  });
  expect(control.values).toEqual(modes);
  const row = initialCondition(project, "v", 1);
  expect(row.device).toBe("gpu");
  expect(row.research?.exclusive).toBe(false);
  expect(JSON.parse(commandPreview(project, row))).toEqual([
    "/runtime/python",
    "-SBu",
    "/code/task.py",
    "--scale=1",
    "3",
    "new test",
    f.seed,
    "$HOME",
    "",
  ]);
  expect(limits(row.research!, true)).toContain("VRAM 제한 없음");
  expect(limits({ ...row.research!, exclusive: true }, true)).toContain(
    "외부 계산 시 대기",
  );
  expect(missingArguments(row)).toEqual([]);
  row.research!.arguments.splice(2, 1);
  expect(missingArguments(row)).toEqual(["note"]);
  expect(f.arguments[2]).toBe("{note}");
});
it("distinguishes available-memory admission from a strict start", () => {
  const device = {
    admission: "available",
    external_count: 4,
    free_bytes: 5200 * 2 ** 20,
    warnings: ["gpu_coexistence", "low_vram"],
  };
  expect(gpuStart(device)).toBe(
    "여유 VRAM 기준 · 시작 시 여유 5200 MiB · 외부 계산 4개",
  );
  expect(gpuWarning(device)).toContain("다른 프로그램");
  expect(gpuWarning(device)).toContain("메모리 할당");
  expect(gpuWarning(null)).toBe("");
  expect(
    gpuStart({ admission: "shared_desktop", window: { samples: 20 } }),
  ).toContain("20개 표본");
  expect(gpuStart({ admission: "exclusive" })).toContain(
    "시작 시 외부 계산 없음",
  );
});
it("uses the configured command spelling for JSON numbers", () => {
  const project = {
    ...p,
    spec: { ...p.spec, parameters: { rate: [0.00001], scale: [1] } },
    arguments: { rate: ["1e-05"], scale: ["1.0"] },
  };
  expect(commandPreview(project, initialCondition(project, "v", 1))).toBe(
    "/usr/bin/python3.14 -ISu /code/task.py --seed 42 --rate 1e-05 --scale 1.0",
  );
});
it("previews deterministic positional order and preserves zero", () => {
  const row = { ...initialCondition(p, "v", 1), seed: 0 };
  expect(commandPreview(p, row)).toBe(
    "/usr/bin/python3.14 -ISu /code/task.py --seed 0 --depth 3 --scale 1",
  );
  expect(signed(-0.05)).toBe("−0.05");
  expect(signed(0)).toBe("0");
});
it("keeps references stable while deleting a condition", () => {
  const rows = [1, 2, 3].map((i) => ({
    ...initialCondition(p, "v", i),
    depends_on: i > 1 ? i - 1 : null,
  }));
  const remaining = removeCondition(rows, 0);
  expect(remaining[0].depends_on).toBeNull();
  expect(remaining[1].depends_on).toBe(1);
  expect(remaining[1].baseline).toBeNull();
});

it("keeps a training pair on the registered backend with the agreed seed", () => {
  for (const mode of ["cpu", "cuda"] as const) {
    const training = {
      ...p,
      spec: {
        ...p.spec,
        entry: "train.py",
        training: mode,
        parameters: { lr: ["0.01", "0.05"] },
      },
      arguments: { lr: ["0.01", "0.05"] },
    };
    const [a, b] = [1, 2].map((i) => initialCondition(training, "v", i));
    expect([a.device, b.device]).toEqual(
      mode === "cpu" ? ["cpu", "cpu"] : ["gpu", "gpu"],
    );
    expect([a.seed, b.seed, a.baseline, b.baseline]).toEqual([17, 17, 1, 1]);
    expect(commandPreview(training, a)).toContain("--seed 17 --lr 0.01");
    expect(commandPreview(training, b)).toContain("--seed 17 --lr 0.05");
  }
});

it("distinguishes device memory, missing per-run memory and a measured zero", () => {
  expect(runVram(null)).toBeNull();
  expect(runVram({ used_bytes: 123, run_vram_bytes: {} })).toBeNull();
  expect(runVram({ run_vram_bytes: { "1": null, "2": 1048576 } })).toBeNull();
  expect(runVram({ run_vram_bytes: { "1": 0 } })).toBe(0);
  expect(runVram({ run_vram_bytes: { "1": 1048576, "2": 2097152 } })).toBe(3);
});

it("uses recorded intervals including short closing samples, not a nominal poll delay", () => {
  const stamps = [0, 495, 994, 1490, 1988, 2490, 2744];
  const samples = stamps.map((ms) => ({ mono_ns: 1_000_000 + ms * 1e6 }));
  expect(resourceSummary(samples)).toBe("최근 표본 7개 · 간격 중앙값 497 ms");
  expect(resourceSummary(samples.slice(0, 4))).toContain("496 ms");
  expect(resourceSummary([{ mono_ns: 1 }, { mono_ns: 4500 }])).toContain(
    "1 ms 미만",
  );
});

it("does not infer cadence from missing, unordered or malformed timestamps", () => {
  expect(resourceSummary([])).toBe("표본 없음");
  expect(resourceSummary([{ mono_ns: 2 }])).toBe("표본 1개");
  for (const stamp of [undefined, null, NaN, Infinity, 1, 2]) {
    expect(
      resourceSummary([{ mono_ns: 2 }, { mono_ns: stamp }, { mono_ns: 8 }]),
    ).toBe("최근 표본 3개 · 간격 미확인");
  }
});

it("renders every free text argument from the registered form", () => {
  const fields = Object.fromEntries([
    ["constructor", "network.constructor"],
    ["toString", "  two\nlines  "],
    ["__proto__", "μ"],
  ]);
  const project = {
    ...p,
    spec: {
      ...p.spec,
      parameters: {},
      research: {
        seed: 0,
        defaults: fields,
        arguments: ["{constructor}", "{toString}", "key={__proto__}"],
      },
      research_environment: { python: "/runtime/python" },
    },
  } as unknown as Project;
  const row = initialCondition(project, "v", 1);
  expect(missingArguments(row)).toEqual([]);
  expect(JSON.parse(commandPreview(project, row)).slice(3)).toEqual([
    "network.constructor",
    "  two\nlines  ",
    "key=μ",
  ]);
});
