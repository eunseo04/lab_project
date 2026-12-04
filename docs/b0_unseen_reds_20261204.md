# B0 새 공격자 실측과 전체 에피소드 기록 — 2026-12-04

Qwen3-8B BF16 + 공개 KEEP 4개의 B0에서 Stealthy·Impact·DegradeService를 각각 2회, 총 6 episodes 실제 측정했다. 시드는 2026120600·2026120601이다. 세 공격자와 두 시드 모두 기존 B0 실측과 겹치지 않는다. GitHub main과 로컬 소스가 6343630인 것을 확인하고 기존 README 및 전체 로컬 완료/partial 이력을 대조했다.

## 신규 성능

공동 보상은 높을수록 좋다. 각 행은 N=2의 기술 통계이며 표준편차는 표본 SD다. 방어 성공률이나 통계적으로 확정된 일반화 성능으로 해석하지 않는다.

| Red | N | 시드 2026120600 보상 | 시드 2026120601 보상 | 평균 공동 보상 | 표본 SD | 평균 초/episode |
|---|---:|---:|---:|---:|---:|---:|
| Stealthy | 2 | -143 | -110 | -126.5 | 23.33 | 694.41 |
| Impact | 2 | -1205 | -827 | -1016.0 | 267.29 | 685.77 |
| DegradeService | 2 | -436 | -369 | -402.5 | 47.38 | 689.23 |

## 기존과 신규 B0 에피소드

아래 13개는 B0의 고유한 완료 trace다. 기존 FiniteState 6개는 서로 다른 설정 버전 3그룹이고 Aggressive 1개도 이전 통신 설정이므로 새 점수와 하나의 평균으로 합치지 않는다.

| 구분 | Red | 시드 | 공동 보상 | 설정 버전 |
|---|---|---:|---:|---|
| 기존 | Aggressive | 215000 | -277 | cage4-support-shift-v1-fixed-update |
| 기존 | FiniteState | 201000 | -232 | cage4-skillpro-one-gpu-pilot-n2 |
| 기존 | FiniteState | 201001 | -209 | cage4-skillpro-one-gpu-pilot-n2 |
| 기존 | FiniteState | 211000 | -184 | cage4-support-shift-v1-fixed-update |
| 기존 | FiniteState | 211001 | -144 | cage4-support-shift-v1-fixed-update |
| 기존 | FiniteState | 1509568777 | -257 | cage4-acd-parity-v1 |
| 기존 | FiniteState | 1932869656 | -191 | cage4-acd-parity-v1 |
| 신규 | DegradeService | 2026120600 | -436 | cage4-acd-parity-v1 |
| 신규 | DegradeService | 2026120601 | -369 | cage4-acd-parity-v1 |
| 신규 | Impact | 2026120600 | -1205 | cage4-acd-parity-v1 |
| 신규 | Impact | 2026120601 | -827 | cage4-acd-parity-v1 |
| 신규 | Stealthy | 2026120600 | -143 | cage4-acd-parity-v1 |
| 신규 | Stealthy | 2026120601 | -110 | cage4-acd-parity-v1 |

## 측정 조건과 검증

소스는 6343630, 모델은 Qwen/Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218이다. BF16, temperature 1.0, actor 최대 192 tokens, controlled-comparison, explicit_zone_pair_v1, acd_original_v1, 공통 관찰 이력과 busy 처리 조건을 사용했다. Skill 학습은 수행하지 않았다.

500 nominal-step에서 joint transition 499개, 공식 채점 transition 498개를 기록했다. trace 2,495행은 Blue 5개 × 499전이이며, 공유 보상은 tick당 한 번만 합산한다. 모델/인코더 파일 24개의 pinned hash, 모델의 고정 가중치·BF16 신원, trace SHA256, 매 tick의 역할·시드·terminal·보상 시계열, 보상 성분 합계를 검증했다. Qwen 호출은 실제 신규 생성이며 캐시된 완료 응답을 새 실측으로 세지 않았다.

| Red | 시드 | 초 | Qwen 정책 호출 | 응답 파싱/타깃 오류 |
|---|---:|---:|---:|---:|
| Stealthy | 2026120600 | 701.48 | 390 | 0 |
| Stealthy | 2026120601 | 687.35 | 401 | 0 |
| Impact | 2026120600 | 680.67 | 382 | 0 |
| Impact | 2026120601 | 690.87 | 383 | 0 |
| DegradeService | 2026120600 | 684.78 | 387 | 0 |
| DegradeService | 2026120601 | 693.69 | 395 | 0 |

응답 오류는 JSON/행동/타깃 파싱 오류다. 환경에서 반환하는 행동 성공 여부나 침해 제거 성공률과 구분한다. 원 논문의 통신 재학습 KEEP 대신 공개 KEEP projection을 사용하므로 원 논문 절대 점수 재현으로 표시하지 않는다.

세 RTX A5000에서 공격자별로 병렬 실행했다. 기록된 총 GPU 점유는 1.1614 GPU-hour이며 각 서버의 기동·점유·정리 시간을 합산했다. CPU/다른 GPU 작업의 동시 실행 조건을 포함한 실제 소요 시간이다. 정상 종료 후 이 작업의 Qwen 서버·worker·포트를 정리했고 남은 작업 GPU PID는 0개다.

## 전체 보관 기록

기존과 신규를 합친 고유 trace는 43개다. 그중 eval 35개, train 8개이며 eval에는 후보 검증도 포함된다. 보관된 실제 완료 결과 파일 57개를 모두 목록에 넣고, 같은 trace를 가진 14개에는 same_trace_as를 표시했다. 이 숫자를 독립 평가 에피소드 수로 합산하지 않는다.

- [전체 episode ledger CSV](../artifacts/b0-unseen-reds-20261204/episode_ledger.csv): 기존/신규, 정책, train/eval/후보 검증 역할, Red, seed, episode ID, 보상, 시간, 원본 경로와 hash.
- [신규 성능과 실행 영수증 JSON](../artifacts/b0-unseen-reds-20261204/summary.json)
- [전체 trace/보상 검증 JSON](../artifacts/b0-unseen-reds-20261204/episode_audit.json)

B2/B3와 파생 비교군의 과거 기록은 이력으로만 포함했다. 이번에는 B0만 실행했다. mock·미완료 partial은 완료 성능에 포함하지 않았다. 원시 trace·reward events·모델 요청 journal·정리 기록은 로컬 research_outputs/b0-unseen-reds-20261204-mx8luv6t에 보존한다.
