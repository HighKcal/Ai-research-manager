import type { Read, Route } from "./types";

const labels: Record<string, string> = {
  remote_disabled: "PC에서 원격 서비스를 준비하세요.",
  remote_unavailable: "PC 연결과 정적 앱을 확인한 뒤 다시 시도하세요.",
  already_paired: "기존 iPhone을 철회한 뒤 연결하세요.",
  pair_not_ready: "iPhone의 패스키와 저장 확인을 기다리세요.",
  pair_expired: "초대가 만료됐습니다. 새 QR을 발급하세요.",
  release_changed: "정적 앱과 PC의 배포 버전이 다릅니다.",
  source_scope: "이 대화에서 선택할 수 있는 코드 파일을 확인하세요.",
  source_changed: "선택한 파일이 달라졌습니다. 사본을 다시 확인하세요.",
  source_too_large:
    "전송할 내용이 너무 큽니다. 선택한 파일 수나 크기를 줄이세요.",
  invalid_baseline: "비교 기준은 같은 프로젝트의 종료된 본 실행을 선택하세요.",
  gpu_metrics_unverified:
    "이 Codex 버전과 모델의 비교 전송은 검증 전입니다. 위 두 수치는 PC에서 비교할 수 있습니다.",
  gpu_metrics_target:
    "프로젝트·버전·전용 계정에 맞는 검증된 허가가 필요합니다.",
  gpu_metrics_consent: "계정 확인, 수치 전송과 요금제 사용 범위를 확인하세요.",
  gpu_metrics_proof: "검증된 합성 시험 두 건과 최종 실행이 필요합니다.",
  gpu_metrics_reply: "답변과 시험 수치가 일치하지 않아 제외했습니다.",
  gpu_advice_stale:
    "분석 대상이 바뀌었거나 기한이 지났습니다. 요약을 다시 확인하세요.",
  gpu_advice_spent: "이 요약은 이미 요청했습니다. 기록을 조회하세요.",
  gpu_advice_integrity: "조언 기록과 근거가 일치하지 않아 제외했습니다.",
  gpu_advice_invalid:
    "검증할 수 없는 제안입니다. 로컬 추천을 사용할 수 있습니다.",
  gpu_disabled: "PC 관리자가 이 서버의 GPU 계획을 껐습니다.",
  gpu_independent: "계획은 다른 행에 의존하지 않는 한 조건으로 작성하세요.",
  gpu_expired: "권한 기한이나 부팅 상태가 바뀌었습니다. 새 계획을 검토하세요.",
  gpu_transformer:
    "T23 전용 코드 세 파일과 프로필을 확인하세요. 시드 179로 원안 재현 또는 여유 우선 자동 선택을 사용하세요.",
  gpu_loss:
    "손실이 유한한 값인지, 고정된 합성 예제의 허용 오차 안인지 확인하세요.",
  gpu_model: "저장된 모델과 실행 기록이 일치하지 않습니다.",
  gpu_adapter: "지원하는 어댑터의 코드·환경·입출력과 일치하지 않습니다.",
  gpu_probe_reserved:
    "시험 목적 인자는 위임된 계획 안에서만 사용할 수 있습니다.",
  gpu_minimum: "원안 재현에 필요한 최소 여유 VRAM을 지정하세요.",
  gpu_mode: "계획 방식과 허용 범위를 확인하세요.",
  gpu_candidates: "지정한 조합과 고정 변수가 등록 양식에 맞는지 확인하세요.",
  gpu_consent: "수락한 범위 또는 계획 상태가 바뀌었습니다.",
  gpu_user_stop: "사용자가 추가 실행을 중지했습니다.",
  gpu_limit: "요구량이 명시한 한도를 초과합니다.",
  gpu_probe_time: "남은 시험 시간 안에 완료할 수 없습니다.",
  gpu_exhausted: "허용된 시작 횟수를 모두 사용했습니다.",
  gpu_sampling: "같은 장치의 최신 표본을 다시 확인합니다.",
  gpu_unverified: "검증한 후보나 실행 근거가 부족합니다.",
  gpu_quota: "제한 시험 범위와 이 PC의 일회성 허가를 확인하세요.",
  gpu_quota_invalid: "이 PC의 할당기 시험 허가 파일을 확인하세요.",
  gpu_meter:
    "실제 CUDA 시험의 시작 조건이나 단계별 관측 근거가 부족합니다. 장치 여유·외부 계산·실행 상세를 확인하세요.",
  gpu_work_changed:
    "시험 간 초기 가중치 또는 입력이 달라 추가 실행을 보류했습니다.",
  gpu_samples: "실행에 귀속된 GPU 표본이 부족합니다.",
  gpu_new_plan: "자동 시도는 새 계획에서 다시 검토하세요.",
  gpu_reuse: "프로필의 재시작 방식과 허용할 조합, 추가 횟수를 확인하세요.",
  gpu_resume:
    "저장 지점을 검증하고 같은 조합으로 재개할 여유를 확인하고 있습니다.",
  gpu_boundary:
    "도중 조절은 모의 장치 또는 별도로 허용한 실제 CUDA 합성 시험의 L3 예제에서만 가능합니다. 장치 출처와 후보 시험 범위를 다시 확인하세요.",
  gpu_control_time: "요청 수신 시각과 갱신 기록이 일치하지 않습니다.",
  gpu_control_unknown: "조절 요청의 수신을 확인할 수 없습니다.",
  gpu_control_evidence: "압박 기록이나 조절 근거를 확인할 수 없습니다.",
  gpu_control_ack: "등록한 조절 요청과 단계별 응답이 일치하지 않습니다.",
  gpu_checkpoint:
    "저장 지점의 버전·근거·파일을 확인하지 못해 재개하지 않습니다.",
  gpu_cooling:
    "이전 실행 정리 후 30초 이상 기다립니다. 다시 측정한 뒤 결정합니다.",
  gpu_external_wait: "외부 점유가 늘었습니다. 여유가 회복될 때까지 기다립니다.",
  gpu_recovery_proof: "이전 실행의 종료·파일·판정 근거를 확인할 수 없습니다.",
  gpu_probe_changed:
    "통과한 시험의 근거가 바뀌었습니다. 새 계획에서 확인하세요.",
  ram_capacity: "필요한 RAM 여유가 생길 때까지 대기합니다.",
  disk_capacity: "저장 공간을 확보한 뒤 다시 확인합니다.",
  gpu_arguments:
    "등록 양식에서 바인딩에 쓰는 옵션 이름과 중복 여부를 확인하세요.",
  gpu_value: "프로필의 쌍과 학습·시험 값이 양식의 허용값에 없습니다.",
  gpu_bindings: "배치, 누적, 시험 목적에 서로 다른 변수를 지정하세요.",
  gpu_contract: "계측 수준의 보고서와 학습 단위, 목적 인자를 확인하세요.",
  duplicate_profile: "같은 버전에 이미 등록한 프로필입니다.",
  stale_preview: "원안과 등록 버전을 다시 확인하고 추천을 새로 계산하세요.",
  profile_changed: "선택한 프로필을 더 이상 사용할 수 없습니다.",
  candidate_changed:
    "선택값이나 자원 여유가 바뀌었습니다. 추천을 다시 확인하세요.",
  effective_batch:
    "모든 후보의 배치와 누적 횟수의 곱이 유효 배치와 같아야 합니다.",
  gpu_time: "시험 한 건의 시간은 전체 시험 한도 이하여야 합니다.",
  codex_disabled: "실제 Codex 꺼짐",
  codex_worker_required: "PC에서 전용 작업자와 격리 검사를 확인하세요.",
  codex_config: "PC의 계정·워크스페이스·모델 범위를 확인하세요.",
  codex_expired: "전송 동의 기한이 지났습니다.",
  codex_login_required: "전용 홈에서 관리 로그인을 확인하세요.",
  codex_catalog:
    "선택한 설치판 모델에서 직접 파일 패치 도구를 확인하지 못했습니다.",
  codex_relay_tls: "격리된 대화의 로컬 HTTPS 연결을 검증하지 못했습니다.",
  codex_routing:
    "워크스페이스 경로를 확인하지 못했습니다. PC의 연결 상태를 확인하세요.",
  codex_routing_401: "전용 홈에서 ChatGPT 로그인을 다시 확인하세요.",
  codex_routing_403: "워크스페이스 접근이 거부됐습니다.",
  codex_routing_429: "계정 확인 요청 한도에 도달했습니다.",
  codex_model_400:
    "Codex가 요청 형식을 거부했습니다. 설치판과 모델 설정을 확인하세요.",
  codex_model_401: "모델 인증에 실패했습니다. 전용 로그인을 확인하세요.",
  codex_model_403: "허용된 계정에서 모델 사용이 거부됐습니다.",
  codex_model_404: "모델 경로나 모델을 찾지 못했습니다.",
  codex_model_422: "모델이 입력 형식을 처리하지 못했습니다.",
  codex_model_426: "설치판 호환 여부를 다시 검증하세요.",
  codex_model_429:
    "모델 사용 한도를 확인하세요. 자동으로 추가 구매하지 않습니다.",
  codex_model_upstream: "모델 서버가 정상 응답을 반환하지 않았습니다.",
  codex_model_stream: "모델의 첫 응답 형식을 확인하지 못했습니다.",
  codex_model_transport:
    "모델 연결이 끊겼습니다. 전송 내역과 사본을 확인하세요.",
  codex_warning:
    "Codex가 대화에 주의 사항을 보냈습니다. 모델과 실행 결과를 확인하세요.",
  model_input: "허용되지 않은 형식의 모델 입력을 차단했습니다.",
  model_scope: "허용한 모델 또는 전송 범위와 일치하지 않습니다.",
  model_route: "허용한 모델 경로 또는 인증 형식과 다릅니다.",
  unapproved_tool: "허용된 도구 계약을 확인하지 못해 전송을 중단했습니다.",
  codex_binary: "검증한 설치판과 다릅니다. 버전과 스키마를 다시 대조하세요.",
  codex_tool_isolation: "도구 격리 검사 실패 · 실제 연결이 차단됐습니다.",
  codex_namespace_denied:
    "현재 실행 환경에서 사용자 격리가 거부됐습니다. PC의 허용된 터미널에서 codex-check --user-service로 확인하세요.",
  worker_service: "PC에서 사용자 서비스와 전용 작업자의 연결을 확인하세요.",
  worker_service_stop:
    "작업자 서비스가 중단됐습니다. PC에서 상태를 확인하세요.",
  invalid_argument: "명령 인자에 사용할 수 없는 문자가 있습니다.",
  argument_scope: "PC에서 등록한 명령 인자만 사용할 수 있습니다.",
  argument_size: "명령 인자가 운영체제의 실행 한도를 넘었습니다.",
  unused_parameter: "설정한 매개변수를 명령 인자에도 포함하세요.",
  invalid_seed: "시드는 정수로 입력하세요.",
  research_environment: "PC의 등록 환경과 설치된 패키지를 확인하세요.",
  codex_outer_isolation: "실행 환경 격리 검사 실패 · 실제 연결이 차단됐습니다.",
  codex_unverified: "격리 프로젝트의 승인·중단·단절 시험을 먼저 확인하세요.",
  codex_not_allowed: "허용된 프로젝트·코드 버전·작업자를 확인하세요.",
  codex_limit: "기존 전송 한도를 모두 사용했습니다.",
  codex_fixture: "시험용 원본과 코드 버전을 대조하세요.",
  codex_consent_changed: "PC에서 허용한 범위가 바뀌었습니다.",
  codex_config_mismatch: "설치판의 유효 정책이 지정한 설정과 다릅니다.",
  unverified_requirements: "로그인·로컬 실행 정책을 확인하지 못했습니다.",
  account_mismatch: "로그인한 계정 또는 워크스페이스가 다릅니다.",
  account_changed: "계정이 변경되어 기존 대화를 잠갔습니다.",
  incomplete_terminal:
    "작업은 끝났지만 항목 종료 또는 요청 해제 기록이 빠졌습니다. PC에서 종료 확인 후 봉인하세요.",
  unconfirmed_terminal:
    "종료 기록을 이력과 대조하지 못했습니다. PC에서 종료와 사본을 확인하세요.",
  effective_policy: "모델 또는 권한이 바뀌어 기존 대화를 잠갔습니다.",
  trial_instruction: "격리 시험에서는 지정된 한 줄 변경 지시만 전송합니다.",
  trial_pc_only: "실제 연동 시험은 PC 관리 화면에서만 진행할 수 있습니다.",
  trial_disconnect:
    "격리 시험에서 송신 직후 연결을 종료했습니다. 재전송하지 마세요.",
  new_trial_required: "시험 작업마다 새 대화 사본을 사용하세요.",
  training_backend: "PC에서 지정한 장치에서만 실행할 수 있습니다.",
  training_not_installed: "PC에서 고정된 학습 환경을 설치하세요.",
  training_pair: "지정된 학습률 두 건과 첫 번째 기준 조건을 확인하세요.",
  training_drift: "학습 환경이 등록 시점과 달라졌습니다.",
  training_form: "선택한 학습 코드와 데이터·시드를 확인하세요.",
  new_pair_required: "새 CUDA 묶음을 등록하고 PC에서 다시 허용하세요.",
  verify_first: "이 판본을 PC에서 먼저 확인하세요.",
  confirm_first: "인용을 먼저 확정하세요.",
  edition_required: "arXiv 번호와 v숫자 또는 DOI와 출판 단계를 입력하세요.",
  invalid_date: "확인한 날짜를 다시 확인하세요.",
  original_unavailable: "등록한 원문 폴더 안에서 파일을 확인할 수 없습니다.",
  path_missing: "지정한 파일 또는 경로가 없습니다.",
  unsafe_path: "사용할 수 없는 경로입니다.",
  unsafe_file: "링크 또는 일반 파일이 아닌 대상은 사용할 수 없습니다.",
  incomplete_citation:
    "위치와 채택 내용, 이유를 모두 기록한 새 인용이 필요합니다.",
  already_linked: "이미 연결한 실행입니다.",
  already_applied: "이미 적용한 버전·경로·심볼입니다.",
  actual_code_required: "실제 사용한 코드 버전을 대조하세요.",
  private_disabled:
    "PC에서 사설 접속 설정이 변경됐습니다. 연결 상태를 확인하세요.",
  display_mode: "앱 실행 환경이 바뀌었습니다. 다시 로그인하세요.",
  standalone_login: "홈 앱 첫 실행을 위해 다시 로그인하세요.",
  notice_expired: "종료된 알림입니다. 받은함에서 요청을 확인하세요.",
  invalid_endpoint: "Apple 푸시 주소를 확인할 수 없습니다.",
  push_disabled: "실제 알림은 꺼져 있습니다. 받은함을 이용하세요.",
  subscription_exists: "먼저 기존 구독을 해제하세요.",
  invalid_login: "로그인 비밀을 확인하세요.",
  sign_in: "세션이 만료되었거나 기기가 철회되었습니다.",
  already_running: "이미 실행 중입니다.",
  rate_limit: "로그인 시도가 많습니다. 1분 뒤에 다시 시도하세요.",
  stale: "다른 기기에서 먼저 변경했습니다. 최신 내용을 확인하세요.",
  registration_used: "이미 등록에 쓴 후보입니다. PC에서 새 범위를 지정하세요.",
  target_changed:
    "검토하던 요청의 대상이나 상태가 바뀌었습니다. 최신 상태를 확인하세요.",
  expired: "만료된 요청입니다. 처리 기록을 확인하세요.",
  unsafe_approval: "이 요청은 허용할 수 없습니다.",
  key_reused: "이미 다른 요청에 사용된 키입니다.",
  low_space: "저장 공간이 부족합니다. PC에서 여유 공간을 확인하세요.",
  admin_only: "PC 관리 권한이 필요합니다.",
  origin: "등록된 주소에서 접속하세요.",
  registration_changed:
    "등록한 폴더 또는 지침이 바뀌었습니다. PC에서 확인하세요.",
  snapshot_changed:
    "저장된 코드나 데이터 사본을 확인할 수 없습니다. 기존 기록을 보존했습니다. PC에서 사본과 백업을 확인하세요.",
  operation_closed: "이 조작은 미접수로 종결되었습니다.",
  invalid_input: "입력 형식과 필수 항목을 확인하세요.",
  active_work: "열린 대화와 진행 중인 실행을 먼저 정리하세요.",
  not_found: "이 기록을 찾을 수 없습니다.",
  storage_error: "저장소를 확인하지 못했습니다.",
  busy: "저장소가 사용 중입니다.",
  offline: "연결이 끊겼습니다. 다시 연결한 뒤 조회하세요.",
  archived: "보관된 프로젝트입니다.",
  timeout: "요청 결과를 확인할 수 없습니다.",
  reset: "목록이 바뀌었습니다. 다시 조회하세요.",
};
export class Fault extends Error {
  constructor(
    public status: number,
    public code: string,
  ) {
    super(labels[code] ?? "처리할 수 없습니다 · " + code);
  }
}
export const standalone = () =>
  window.matchMedia("(display-mode: standalone)").matches ||
  (navigator as Navigator & { standalone?: boolean }).standalone === true;
export const operationKey = () => crypto.randomUUID().replaceAll("-", "");
export const validKey = (key: string) => /^[a-f0-9]{32}$/.test(key);

export async function api<T>(
  path: string,
  opts: { body?: unknown; csrf?: string; signal?: AbortSignal } = {},
): Promise<T> {
  const abort = new AbortController();
  // A revision can include a multi-GB dataset. Allow explicit cancellation
  // without treating the normal copy time as a lost response.
  const timer =
    opts.body !== undefined && path.endsWith("/revisions")
      ? undefined
      : setTimeout(() => abort.abort(), 15000);
  const cancel = () => abort.abort();
  if (opts.signal?.aborted) cancel();
  opts.signal?.addEventListener("abort", cancel);
  try {
    const headers = new Headers();
    if (standalone()) headers.set("X-AIRM-Display", "standalone");
    if (opts.body !== undefined)
      headers.set("Content-Type", "application/json");
    if (opts.csrf) headers.set("X-CSRF-Token", opts.csrf);
    const response = await fetch("/api/v1" + path, {
      method: opts.body === undefined ? "GET" : "POST",
      headers,
      credentials: "same-origin",
      cache: "no-store",
      redirect: "error",
      signal: abort.signal,
      body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
    });
    const payload = await response.json();
    if (!response.ok)
      throw new Fault(response.status, payload.code ?? "unknown");
    return payload;
  } catch (err) {
    if (err instanceof Fault) throw err;
    throw new Fault(0, abort.signal.aborted ? "timeout" : "offline");
  } finally {
    clearTimeout(timer);
    opts.signal?.removeEventListener("abort", cancel);
  }
}

export const explain = (code: string) => labels[code] ?? code;

export function currentRead(
  candidate: Read,
  latest: Read | undefined,
  floor: number,
) {
  return (
    candidate.as_of_seq >= floor &&
    (!latest ||
      (candidate.generation === latest.generation &&
        candidate.as_of_seq >= latest.as_of_seq))
  );
}
export function snapshotPath(route: Route) {
  const query = new URLSearchParams();
  const page = route.page;
  query.set(
    "view",
    page === "admin"
      ? "admin"
      : route.project
        ? page === "code"
          ? "code"
          : "project"
        : "home",
  );
  if (route.project) query.set("project_id", route.project);
  if (route.history) query.set("history", "true");
  return "/snapshot?" + query;
}
export const encodeRoute = (r: Route) =>
  [
    r.page,
    r.project || "",
    r.id || "",
    r.history ? "past" : "",
    r.baseline || "",
    r.dialog || "",
  ].join("/");
export function parseRoute(hash: string): Route {
  const [page, project, id, history, baseline, dialog] = hash
    .replace(/^#/, "")
    .split("/");
  if (page === "notice")
    return validKey(id)
      ? { page: "inbox", notice: id }
      : { page: "inbox", history: false };
  return {
    page:
      page === "experiments" ||
      page === "tasks" ||
      page === "papers" ||
      page === "inbox" ||
      page === "code" ||
      page === "admin" ||
      page === "settings"
        ? page
        : "home",
    project: validKey(project) ? project : undefined,
    id: validKey(id) ? id : undefined,
    history: history === "past",
    dialog: validKey(dialog) ? dialog : undefined,
    baseline: validKey(baseline) ? baseline : undefined,
  };
}
