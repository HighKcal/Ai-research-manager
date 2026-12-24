import type { GpuSummary } from "./types";

const quality = {
  complete: "관측 기준 충족",
  partial: "일부 관측",
  missing: "미측정",
  invalid: "기록 오류",
};
const origins = { measured: "실측", simulated: "모의", unknown: "출처 미확인" };
const reasons: Record<string, string> = {
  not_started: "실행을 시작하지 않았습니다.",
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
export function GpuObservation({ summary: s }: { summary: GpuSummary }) {
  const d = s.details;
  return (
    <section className="gpu-observation" aria-label="전체 실행 GPU 요약">
      <header className="spread">
        <h3>전체 실행 구간</h3>
        <span>
          {origins[s.source]} · {quality[s.quality]}
          {s.legacy && " · 이전 기록 재계산"}
        </span>
      </header>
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
          <small>
            같은 시점의 실행 프로세스만 합산합니다. 표본 사이의 순간 최대는 더
            높을 수 있습니다.
          </small>
          <details>
            <summary>관측 근거와 제외 구간</summary>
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
