import type { GpuSummary } from "./types";
import type { ControlEvidence, Failure, Pressure } from "./gpu";

const quality = {
  complete: "관측 기준 충족",
  partial: "일부 관측",
  missing: "미측정",
  invalid: "기록 오류",
};
const origins = { measured: "실측", simulated: "모의", unknown: "출처 미확인" };
const reasons: Record<string, string> = {
  not_started: "실행을 시작하지 않았습니다.",
  gpu_integrity: "종료 시점의 관측과 달라 측정값을 제외했습니다.",
  interval_missing: "실행 구간이 확정되지 않았습니다.",
  trace_missing: "자원 기록이 없습니다.",
  empty_trace: "자원 기록이 비어 있습니다.",
  summary_error: "전체 기록을 집계하지 못했습니다.",
};

export function memory(bytes: number | null | undefined) {
  if (bytes == null) return "미측정";
  if (bytes > 0 && bytes < 104858) return bytes.toLocaleString("ko-KR") + " B";
  return (bytes / 2 ** 20).toFixed(1) + " MiB";
}
function elapsed(ms: number | null | undefined) {
  if (ms == null) return "미측정";
  return ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + "초";
}
const classes: Record<string, string> = {
  cuda_oom_confirmed: "CUDA 메모리 부족 확인",
  suspected_oom: "메모리 부족 추정 · 로그 단서만 있음",
  host_oom: "호스트 메모리 부족",
  numeric: "수치 오류",
  runtime: "실행 환경 오류",
  storage: "저장 오류",
  data: "데이터 오류",
  policy_stop: "설정한 제한 또는 감시 조건으로 중지",
  unknown_failure: "실패 원인 미확인",
};
const stages: Record<string, string> = {
  load: "모델 적재",
  group: "표본 묶음 준비",
  input: "입력 전송",
  forward: "순전파",
  backward: "역전파",
  optimizer: "가중치 갱신",
  validation: "검증",
  save: "저장",
};
export function FailureInfo({ failure: f }: { failure?: Failure | null }) {
  if (!f) return null;
  return (
    <div>
      <p>
        <strong>
          {f.allocator_test
            ? "시험용 CUDA 할당기 한도 초과"
            : (classes[f.class] ?? classes.unknown_failure)}
        </strong>
        {f.phase && " · " + (stages[f.phase] ?? f.phase)}
        {f.guard && " · " + f.guard}
        {f.requested_b != null && " · 할당 요청 " + memory(f.requested_b)}
      </p>
      <small>
        {f.rising
          ? "같은 크기의 단계에서 할당량이 늘고 있습니다. 메모리 해제를 확인하세요."
          : f.reducible
            ? "더 작은 조합을 검토할 수 있습니다. 추가 시작에는 위임과 남은 한도가 필요합니다."
            : "이 원인으로 자동 재시도하지 않습니다. 종료 기록과 상세 로그를 확인하세요."}
      </small>
    </div>
  );
}
export function PressureInfo({
  pressure: p,
  online = false,
  live = false,
}: {
  pressure?: Pressure | null;
  online?: boolean;
  live?: boolean;
}) {
  if (
    !p ||
    (!p.episodes && !(p.external_jump_b && p.external_jump_b >= 256 * 2 ** 20))
  )
    return null;
  return (
    <p role={live && p.active ? "status" : undefined}>
      <strong>{live ? "최근 표본" : "실행 구간"}</strong>
      {" · "}
      {p.episodes > 0 && (
        <>
          여유 {memory(p.headroom_b)} 미만 3회 연속 · {p.episodes}구간 ·{" "}
          {p.active ? "마지막 관측 시 압박" : "회복 확인"}{" "}
        </>
      )}
      {p.external_jump_b != null && (
        <>외부 점유 증가 최대 {memory(p.external_jump_b)} </>
      )}
      {!online && "이 경고만으로 실행을 중지하지 않습니다."}
    </p>
  );
}
export function ControlInfo({ data }: { data?: ControlEvidence }) {
  const c = data?.control;
  if (!c) return null;
  const a = c.ack;
  const saving = c.action === "save_and_exit";
  return (
    <section
      aria-label={data?.cuda_control ? "실제 CUDA 도중 조절" : "모의 도중 조절"}
    >
      <strong>
        {data?.cuda_control ? "실제 CUDA" : "모의"} 도중 조절 ·{" "}
        {saving ? "저장 후 종료" : "배치 축소"}
      </strong>
      {data?.cuda_control === "trial_reserve" && (
        <p>
          시험용 여유 기준 8,192 MiB를 사용했습니다. 실제 메모리 부족 판정과
          구분하세요.
        </p>
      )}
      {c.state === "idle" ? (
        <p>요청이 없어 처음 조합을 유지했습니다.</p>
      ) : c.state === "applied" && a?.seq === 1 && a.applied_update != null ? (
        <>
          <p>
            요청 {a.seq} ·{" "}
            {saving
              ? `${a.applied_update}회 갱신 직후 저장`
              : `${a.applied_update}회차부터 축소`}
          </p>
          {data?.segments?.map((part, i) => {
            const units = data.segment_work?.[i];
            return (
              <p key={part.start}>
                {part.start}~{part.end}회 · {part.pair.join(" × ")}
                {units && (
                  <>
                    {" "}
                    · {units.samples}개 샘플 ·{" "}
                    {units.tokens.toLocaleString("ko-KR")}토큰
                  </>
                )}
              </p>
            );
          })}
        </>
      ) : c.state === "rejected" ? (
        <p>
          적용 거절 ·{" "}
          {a?.reason === "expired"
            ? "갱신 기한이 지났습니다."
            : "수신 내용이 계획과 다릅니다."}
        </p>
      ) : (
        <p>
          요청과 응답을 확인할 수 없어 적용 여부와 처리량을 확정하지 않았습니다.
        </p>
      )}
    </section>
  );
}

export function GpuObservation({ summary: s }: { summary: GpuSummary }) {
  const d = s.details;
  const span = d.vram_window;
  return (
    <section className="gpu-observation" aria-label="전체 실행 GPU 요약">
      <header className="spread">
        <h3>전체 실행 구간</h3>
        <span>
          {origins[s.source]} · {quality[s.quality]}
          {s.legacy && " · 이전 기록 재계산"}
        </span>
      </header>
      {d.cuda_window && (
        <details>
          <summary>
            CUDA 작업 구간 ·{" "}
            {d.cuda_window.quality === "complete"
              ? "단계 확인 완료"
              : "근거 부족"}
          </summary>
          <p>
            학습 프로그램이 각 단계 직후 대기할 때 감독자가 같은 실행의 GPU
            사용량을 확인합니다. 준비와 종료를 포함한 전체 실행의 결측은 그대로
            남습니다.
          </p>
          {d.cuda_window.samples != null && (
            <p>
              구간 내 {d.cuda_window.samples}개 · 실행 VRAM 표본 최대{" "}
              {memory(d.cuda_window.peak_b)} · 최대 공백{" "}
              {elapsed(
                d.cuda_window.max_gap_ns == null
                  ? null
                  : d.cuda_window.max_gap_ns / 1e6,
              )}{" "}
              · 종료 시 소속 미확인 {d.cuda_window.unresolved_tail}개
            </p>
          )}
          <ol>
            {d.cuda_window.boundaries?.map(({ edge, pid_b, ram_b, free_b }) => (
              <li key={edge[0]}>
                {edge[1]} · 실행 {memory(pid_b)} · 장치 여유 {memory(free_b)} ·
                서비스 RAM {memory(ram_b)}
              </li>
            ))}
          </ol>
        </details>
      )}
      {d.report?.checkpoint && (
        <details>
          <summary>저장 세대 · {d.report.updates}회 갱신</summary>
          <p>
            이 실행의 갱신 {d.report.first_update}~{d.report.updates}회 ·{" "}
            {d.report.checkpoint.bytes.toLocaleString("ko-KR")} B
          </p>
          <p>
            완료 목록 SHA-256 <code>{d.report.checkpoint.manifest_hash}</code>
          </p>
        </details>
      )}
      <ControlInfo data={d.report} />
      <FailureInfo failure={d.failure} />
      <PressureInfo pressure={d.pressure} online={!!d.report?.control} />
      {d.reason ? (
        <p>
          {reasons[d.reason] ??
            "실행과 자원 기록이 일치하지 않아 집계에서 제외했습니다."}{" "}
          <code>{d.reason}</code>
        </p>
      ) : (
        <>
          <div className="gpu-values">
            <div>
              <small>실행 VRAM 표본 최대</small>
              <strong>{memory(s.run_peak_b)}</strong>
              {d.peak_offset_ms != null && (
                <small>시작 후 {elapsed(d.peak_offset_ms)}</small>
              )}
            </div>
            <div>
              <small>장치 최소 여유</small>
              <strong>{memory(s.free_min_b)}</strong>
            </div>
            <div>
              <small>서비스 RAM 표본 최대</small>
              <strong>{memory(s.ram_peak_b)}</strong>
            </div>
          </div>
          <p>
            실행 {elapsed(d.duration_ms)} · 구간 내 {s.sample_count}개 · 결측{" "}
            {s.missing_count}개 · 최대 공백 {elapsed(s.max_gap_ms)}
          </p>
          {span ? (
            <p>
              실행 VRAM 결측 · 첫 관측 전 {span.before_first}개 · 관측 사이{" "}
              {span.between}개 · 마지막 관측 후 {span.after_last}개
            </p>
          ) : s.sample_count > 0 && s.sample_count === s.missing_count ? (
            <p>실행 프로세스의 VRAM을 확인한 표본이 없습니다.</p>
          ) : null}
          <small>
            같은 시점의 실행 프로세스만 합산합니다. 표본 사이의 순간 최대는 더
            높을 수 있습니다.
          </small>
          <details>
            <summary>관측 근거와 제외 구간</summary>
            {span && (
              <p>
                시작 후 첫 VRAM 관측 {elapsed(span.first_ms)} · 마지막 관측{" "}
                {elapsed(span.last_ms)}
              </p>
            )}
            <p>
              시작 전 {d.before}개 · 종료 후 {d.after}개 제외 · 외부 계산 최대{" "}
              {d.external_count_max == null
                ? "미측정"
                : d.external_count_max + "개"}{" "}
              · 외부 VRAM 표본 최대 {memory(d.external_peak_b)}
            </p>
            {d.attributed === false && (
              <p>일부 표본의 서비스 소속을 확인할 수 없습니다.</p>
            )}
            <p>
              장치 {d.uuid} · 드라이버 {d.driver ?? "미확인"}
            </p>
            <p>
              서비스 CPU 증가량{" "}
              {d.cpu_delta_usec == null
                ? "미측정"
                : (d.cpu_delta_usec / 1e6).toFixed(3) + "초"}{" "}
              · cgroup 메모리 최고치 {memory(d.memory_peak_b)}
            </p>
            {Object.entries(d.errors ?? {}).map(([name, count]) => (
              <p key={name}>
                {name} · {count}건
              </p>
            ))}
            <code>SHA-256 {s.trace_hash}</code>
          </details>
        </>
      )}
    </section>
  );
}
