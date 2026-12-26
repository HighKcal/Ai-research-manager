import type { Condition, Project, ResearchOptions } from "./types";

// Native option labels and comparison rows collapse spaces. Keep the label
// reversible, including empty arguments and literal backslashes.
export function literalText(value: unknown) {
  return JSON.stringify(value).replace(
    / {2,}|[^\S ]|[\u200b-\u200f\u202a-\u202e\u2060-\u206f]/g,
    (text) =>
      ("\\u" + text.charCodeAt(0).toString(16).padStart(4, "0")).repeat(
        text.length,
      ),
  );
}

export function initialCondition(
  p: Project,
  revision_id: string,
  index: number,
): Condition {
  const f = p.spec.research;
  return {
    name: p.spec.training
      ? "학습률 " + p.spec.parameters.lr[(index - 1) % 2]
      : "조건 " + index,
    seed: f?.seed ?? (p.spec.training ? 17 : 42),
    revision_id,
    device:
      p.spec.training === "cuda" || (f && p.spec.gpu_uuid) ? "gpu" : "cpu",
    form_version: p.form_version,
    ...(f
      ? {
          research: {
            arguments: [...f.arguments],
            exclusive: f.exclusive || f.sharing === "exclusive",
            timeout_s: f.timeout_s,
            memory_limit_mib: f.memory_limit_mib,
            vram_limit_mib: f.vram_limit_mib,
            min_vram_mib: f.min_vram_mib ?? p.spec.min_vram_mib,
          },
        }
      : {}),
    parameters: {
      ...f?.defaults,
      ...Object.fromEntries(
        Object.entries(p.spec.parameters).map(([k, v]) => [
          k,
          p.spec.training && k === "lr" ? v[(index - 1) % 2] : v[0],
        ]),
      ),
    },
    baseline: 1,
    depends_on: null,
    hypothesis: null,
  };
}

// The catalog guarantees distinct argv strings, including for mixed types.
// Preserve Python's spelling of numbers (e.g. 1.0 beside the string "1").
export function argumentText(p: Project, key: string, value: number | string) {
  return p.arguments[key][p.spec.parameters[key].indexOf(value)];
}

export function parameterChoices(p: Project) {
  return Object.entries(p.spec.parameters).map(([key, options]) => ({
    key,
    options,
    // Built-in forms identify options by JSON value. User programs expose
    // the registered argv instead. Neither depends on the rendered label.
    values: p.spec.research
      ? p.arguments[key]
      : options.map((value) => JSON.stringify(value)),
  }));
}

export function commandPreview(p: Project, c: Condition) {
  if (c.research) {
    const values = new Map<string, string>([["seed", String(c.seed)]]);
    for (const [key, value] of Object.entries(c.parameters)) {
      if (Object.hasOwn(p.spec.parameters, key)) {
        values.set(key, argumentText(p, key, value));
      } else {
        values.set(key, String(value));
      }
    }
    return JSON.stringify([
      p.spec.research_environment!.python,
      "-SBu",
      "/code/" + p.spec.entry,
      ...c.research.arguments.map((token) =>
        token.replace(
          /\{([A-Za-z_][A-Za-z_0-9.-]*)\}/g,
          (literal, key) => values.get(key) ?? literal,
        ),
      ),
    ]);
  }
  const args = [
    "/usr/bin/python3.14",
    "-ISu",
    "/code/" + p.spec.entry,
    "--seed",
    c.seed,
  ];
  for (const key of Object.keys(c.parameters).sort()) {
    args.push("--" + key, argumentText(p, key, c.parameters[key]));
  }
  return args.join(" ");
}
export function missingArguments(row: Condition) {
  if (!row.research) return [];
  const tokens = row.research.arguments;
  return Object.keys(row.parameters).filter(
    (k) => !tokens.some((t) => t.includes("{" + k + "}")),
  );
}
export function limits(options: ResearchOptions, gpu: boolean) {
  const cap = (value: number | null, unit: string) =>
    value === null ? "제한 없음" : value + unit;
  const text = [
    "시간 " + cap(options.timeout_s, "초"),
    "RAM " + cap(options.memory_limit_mib, " MiB"),
  ];
  if (gpu)
    text.push(
      options.min_vram_mib
        ? "필요 여유 VRAM " + options.min_vram_mib + " MiB"
        : "시작 여유량 미지정",
      "VRAM " + cap(options.vram_limit_mib, " MiB"),
      ...(options.exclusive ? ["외부 계산 시 대기·중단"] : []),
    );
  return text.join(" · ");
}

export const sharingText = {
  available:
    "여유 VRAM이 있으면 시작합니다. 다른 앱의 GPU 사용은 경고만 표시합니다.",
  desktop: "시작 전 10초간 저부하인 등록된 데스크톱 앱만 허용합니다.",
  exclusive:
    "외부 계산이 없을 때만 시작하며 새 외부 계산을 감지하면 이 실행을 중단합니다.",
};
const gpuMessages: Record<string, string> = {
  gpu_coexistence: "다른 프로그램도 GPU를 사용 중입니다.",
  gpu_pressure: "시작 시 GPU 사용률이 높아 학습이 느려질 수 있습니다.",
  low_vram: "여유 VRAM이 적어 메모리 할당이 실패할 수 있습니다.",
  gpu_telemetry: "사용률 또는 온도를 확인하지 못했습니다.",
};
export function gpuWarning(reading?: Record<string, unknown> | null) {
  const codes = reading?.warnings;
  return Array.isArray(codes)
    ? codes.map((k) => gpuMessages[k] ?? String(k)).join(" ")
    : "";
}
export function gpuStart(device: Record<string, unknown>) {
  const samples = (device.window as { samples?: number } | undefined)?.samples;
  return [
    device.admission === "available"
      ? "여유 VRAM 기준"
      : device.admission === "shared_desktop"
        ? "데스크톱 앱과 함께 실행"
        : device.admission === "exclusive"
          ? "시작 시 외부 계산 없음"
          : "시작 조건 미확인",
    typeof device.free_bytes === "number" &&
      "시작 시 여유 " + Math.floor(device.free_bytes / 2 ** 20) + " MiB",
    typeof device.external_count === "number" &&
      "외부 계산 " + device.external_count + "개",
    !!samples && "시작 전 " + samples + "개 표본",
  ]
    .filter(Boolean)
    .join(" · ");
}
export function removeCondition(rows: Condition[], index: number) {
  const link = (id: number | null) =>
    id === index + 1 ? null : id && id > index + 1 ? id - 1 : id;
  return rows
    .filter((_, i) => i !== index)
    .map((r) => {
      const baseline =
        typeof r.baseline === "number" ? link(r.baseline) : r.baseline;
      const dependency = link(r.depends_on);
      if (baseline === r.baseline && dependency === r.depends_on) return r;
      return {
        ...r,
        baseline,
        depends_on: dependency,
        hypothesis: baseline ? r.hypothesis : null,
      };
    });
}
export function signed(value: number) {
  return (value > 0 ? "+" : "") + String(value).replace("-", "−");
}

// Report the observed spacing. Probe costs and the last partial interval vary.
export function resourceSummary(samples: { mono_ns?: number | null }[]) {
  if (!samples.length) return "표본 없음";
  if (samples.length === 1) return "표본 1개";
  const count = `최근 표본 ${samples.length}개 · `;
  const gaps: number[] = [];
  let previous = 0;
  for (const { mono_ns: stamp } of samples) {
    if (stamp == null || !Number.isInteger(stamp) || stamp <= previous)
      return count + "간격 미확인";
    if (previous) gaps.push(stamp - previous);
    previous = stamp;
  }
  gaps.sort((a, b) => a - b);
  const middle = Math.floor(gaps.length / 2);
  const median =
    gaps.length % 2 ? gaps[middle] : (gaps[middle - 1] + gaps[middle]) / 2;
  return (
    count +
    "간격 중앙값 " +
    (median < 1e6 ? "1 ms 미만" : Math.round(median / 1e6) + " ms")
  );
}

// Only process allocations attributed by the supervisor belong to this run.
export function runVram(gpu: Record<string, unknown> | null): number | null {
  const amounts = gpu?.run_vram_bytes;
  if (!amounts || typeof amounts !== "object" || Array.isArray(amounts))
    return null;
  const readings: unknown[] = Object.values(amounts);
  if (!readings.length) return null;
  let sum = 0;
  for (const v of readings) {
    if (typeof v !== "number" || !Number.isSafeInteger(v) || v < 0) return null;
    sum += v;
  }
  return sum / 2 ** 20;
}

export const reasons: Record<string, string> = {
  unattributed_service:
    "소속을 확인할 수 없는 실행 서비스가 있어 배정을 보류합니다. PC에서 이전 실행을 확인하세요.",
  service_query:
    "이전 실행의 종료 상태를 확인할 수 없습니다. PC에서 사용자 서비스를 확인하세요.",
  creation_uncertain:
    "감독 서비스 생성 여부를 확인하지 못했습니다. 같은 요청을 다시 보내지 않습니다.",
  unbound_service: "실행 ID와 감독 서비스의 연결을 확인하지 못했습니다.",
  launch_unconfirmed:
    "시작 권한은 사용됐지만 프로세스의 시작 기록을 확인하지 못했습니다. 같은 실행을 다시 시작하지 않습니다.",
  child_unconfirmed:
    "시작 기록에 있는 프로세스가 이 실행에 속해 계속 동작하는지 확인하지 못했습니다.",
  lost_directory:
    "원장에 시작 기록이 있지만 실행 폴더를 찾을 수 없습니다. PC에서 저장 위치를 확인하세요.",
  evidence_conflict:
    "실행 원장과 감독 기록을 대조할 수 없어 다음 배정을 보류합니다. PC에서 시작·종료 기록을 확인하세요.",
  evidence_missing:
    "원장에 있는 시작 또는 종료 기록의 파일이 없어 다음 배정을 보류합니다.",
  evidence_unavailable:
    "실행 기록을 읽을 수 없어 다음 배정을 보류합니다. PC에서 저장 위치와 접근 권한을 확인하세요.",
  busy: "GPU 계산 프로세스 감지",
  gpu_load: "GPU 부하가 높아 대기 중",
  memory_limit: "실행 메모리 감시 한도 초과",
  research_environment: "등록한 Python 환경을 확인할 수 없습니다.",
  research_form: "PC에 등록된 양식과 실행 계획이 다릅니다.",
  storage_busy: "데이터베이스 잠금으로 상태 확인 지연",
  absent: "장치 없음",
  probe_error: "조회 실패",
  training_held: "PC에서 이 묶음의 CUDA 실행을 허용해야 합니다.",
  training_expired: "CUDA 시작 허용 기한 만료",
  training_drift: "학습 환경 또는 양식이 변경되었습니다.",
  training_device: "등록한 RTX 장치와 드라이버 확인 필요",
  training_not_installed: "학습 환경 설치 필요",
  training_versions: "학습 패키지 버전 불일치",
  training_trajectory:
    "단계별 손실·기울기 또는 최종 가중치가 검산 결과와 다릅니다.",
  training_observations: "학습 관측의 순서나 실행 정보가 일치하지 않습니다.",
  training_checkpoint: "체크포인트와 실행 조건·검증 손실이 일치하지 않습니다.",
  cuda_evidence:
    "CUDA 실행과 장치·메모리 표본의 일치 여부를 확인할 수 없습니다.",
  insufficient_memory: "장치 여유 메모리 부족",
  monitor_lost: "GPU 감시 신호 또는 자원 표본 확인 불가",
  supervisor_lost: "실행 감독과의 연결 끊김",
  vram_limit: "프로세스 VRAM 한도 초과",
  external_compute: "외부 계산 점유 감지",
  time_limit: "실행 시간 초과",
  gpu_unverified: "실환경 검증 필요",
  input_drift: "등록 후 코드 또는 데이터 변경",
  snapshot_changed: "사본 변경",
  low_space: "공간 부족",
  environment_changed: "실행 환경 변경",
  dependency_failed: "선행 조건 불충족",
  device_revoked: "제출 기기 철회",
  missing_exit: "종료 증거 없음",
  different_evaluation: "평가 조건 또는 출처가 다릅니다.",
  partial: "정상 종료하지 않은 부분값입니다.",
  missing_or_invalid: "유효한 완결값이 없습니다.",
};
