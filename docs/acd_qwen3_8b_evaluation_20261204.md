# Qwen3-8B ACD 평가 확인 — 2026-12-04

기존 실측의 모델은 이미 **Qwen/Qwen3-8B BF16**이다. 기본 혼합팀(B0/E0, LLM 1개 + KEEP 4개)은 FiniteState 시드 6개와 Aggressive 시드 1개가 완료돼 있다. Stealthy·Impact·Degrade와 전원 LLM 구성의 완료된 Qwen 실측은 없다. 이번 새 실측은 **0 episode**다. RTX A5000 4장 모두 다른 사용자의 compute 프로세스가 점유했고, 사용자가 지정한 “남는 GPU만 사용” 조건에 따라 `deferred_no_free_gpu`로 종료했다.

## 기존에 측정한 에피소드

아래는 Skill을 추가하지 않은 B0/E0 혼합팀만의 결과다. B1/B2/B3의 Skill 실험, 훈련, 후보 검증, mock 실행을 기본 ACD 평가에 합치지 않았다. 보상은 높을수록 좋으며, 버전·프롬프트·통신 조건이 다른 행을 하나의 평균으로 합치지 않는다.

| 버전/실행 | Red | 시드 | 공동 return | 2회 평균 ± 표본 SD |
|---|---|---:|---:|---:|
| one-gpu-pilot-n2 | FiniteState | 201000 | -232 | -220.5 ± 16.26 |
| one-gpu-pilot-n2 | FiniteState | 201001 | -209 | 위와 같음 |
| acd-parity-v1 | FiniteState | 1932869656 | -191 | -224.0 ± 46.67 |
| acd-parity-v1 | FiniteState | 1509568777 | -257 | 위와 같음 |
| support-shift-v1-fixed-update | FiniteState | 211000 | -184 | -164.0 ± 28.28 |
| support-shift-v1-fixed-update | FiniteState | 211001 | -144 | 위와 같음 |
| support-shift-v1-fixed-update | Aggressive | 215000 | -277 | N=1, SD 없음 |

각 결과 파일의 `episode_id`는 별도 실행 디렉터리 안의 번호라서 대부분 0이다. 에피소드는 시드·실행 경로·설정·trace SHA256으로 식별한다. 정확한 경로와 설정은 [episode_audit.json](../artifacts/acd-qwen3-8b-20261204/episode_audit.json)의 `episodes`와 `baseline_coverage`에 있다.

전부 500 nominal-step 조건이며, 실제 joint transition은 499개, 공식 채점 transition은 498개다. 원시 trace 2,495행은 499 tick × Blue 5개의 기록이다. 공유 보상은 tick당 한 번만 더했다. trace SHA256, 시드, 매 tick의 다섯 에이전트와 정책 역할, terminal 표시, 원시/채점 보상 시계열을 재검증했다. 전체 기존 기록에서 고유한 실제 에피소드 37개를 확인했고 복사본 14개를 중복으로 제외했다. 미완료 partial 1개와 mock 결과 2개는 완료 실측에 포함하지 않았다.

## 논문 조건과 현재 코드의 차이

[논문 v2](https://arxiv.org/pdf/2505.04843)는 조건별 2 episodes × 500 steps, temperature 1, 네 가지 Blue 구성과 다섯 Red 정책을 설명한다. 혼합팀은 `blue_agent_4`가 LLM이고 나머지 네 개가 KEEP다. 원 논문의 시드 목록은 공개된 본문에 없어 동일한 초기 기업망/공격 궤적 자체를 복원했다고 볼 수 없다.

기존 일곱 B0 결과는 `controlled-comparison`으로 추가 관찰 이력(`evidence_v1`), 행동 계약(`explicit` 또는 `explicit_zone_pair_v1`), busy 시 모델 호출 생략을 사용했다. 예전 두 그룹은 `legacy_local_v1` 통신이고 acd-parity-v1 그룹은 `acd_original_v1`이다. 따라서 기존 점수는 **모델만 바꾼 원본 프롬프트 평가가 아니다**.

새 [평가 설정](../research_configs/acd-qwen3-8b.yaml)은 E0, `paper-compatible`, 원본 ACD 시스템 프롬프트/관찰 formatter, `legacy` 행동 계약, 추가 관찰 이력 없음, busy에서도 모델 호출, temperature 1을 사용한다. Skill 선택·학습·가중치 업데이트는 없다. 기존 연구의 기본 B0 설정은 그대로 유지한다.

여전히 명시해야 할 구현 차이는 있다. [고정한 코드 원본](https://github.com/r4wd3r/llms-are-acd/tree/81ff29a0d8f7a7184cafecc62c39945d03acdda6)의 KEEP 파일 5개와 로컬 공개 KEEP 파일 5개는 각각 SHA256이 같고 입력 차원은 192다. 논문에서 설명하는 8-bit 통신용 재학습 가중치를 별도로 확보한 것은 아니다. 현재 bridge의 8→3 통신 projection, 검증된 로컬 JSON parser, 한 번의 joint step을 유지한다. 원본 artifact의 mixed wrapper는 phase/graph wrapper에서 각각 step을 호출하므로 현재 bridge와 궤적이 같다고 주장하지 않는다. Qwen은 기존 서버의 non-thinking 생성과 192-token 상한을 사용한다. 새 결과도 논문의 절대 점수 재현으로 표시하지 않는다.

## 빠진 조건과 전원 LLM 실행 가능성

| Red | 기존 혼합팀 완료 | 기존 전원 LLM 완료 |
|---|---:|---:|
| FiniteState | 6 (서로 다른 설정 3그룹 × 2회) | 0 |
| Aggressive | 1 | 0 |
| Stealthy | 0 | 0 |
| Impact | 0 | 0 |
| Degrade | 0 | 0 |

기존 support-shift 조건을 그대로 확장하면 Aggressive 1회와 나머지 세 Red 각 2회가 부족하다. 전원 LLM은 다섯 Red 모두 각 2회가 부족하다. 원본 프롬프트 조건은 기존 결과를 재사용할 수 없어 **혼합팀 10회 + 전원 LLM 10회**를 별도 계획했다. 두 구성과 다섯 Red에 시드 `2026120400`, `2026120401`을 공통 적용한다. 이는 대응 재현 평가이며 원 논문의 시드나 새로운 독립 holdout이라고 주장하지 않는다.

전원 LLM은 하나의 Qwen 서버/가중치를 다섯 Blue 정책이 공유하고 행동을 순서대로 요청한다. 모델 5개를 GPU에 복제할 필요가 없다. 실제 CybORG에서 다섯 Red 각각 6 nominal-step의 CPU 실행을 검증했다. 모두 다섯 Blue가 동일한 **테스트 backend**를 호출했고 KEEP 가중치를 로드하지 않았다. 이 검사는 연결/구성 검증이며 Qwen 추론 성능 측정이 아니다. 파일 24개의 pinned 모델/encoder SHA256 검증도 통과했다.

실행 시점의 GPU 0/1/2/3 여유 메모리는 각각 약 2GB였고, 모두 기존 compute PID가 있었다. 평가 실행기는 compute PID가 없고 21,000MiB 이상 비어 있는 GPU만 선택한다. 최종 상태·GPU 스냅샷·검증 요약은 [execution_receipt.json](../artifacts/acd-qwen3-8b-20261204/execution_receipt.json)에 있다. 사용할 GPU가 없어 모델/평가 worker를 시작하지 않았고, 새 GPU 사용량은 0이다. 종료 시 jeonges 소유 GPU compute 프로세스도 0개여서 종료할 대상은 없었다.

## 저장 위치와 실행 명령

Git에는 이 보고서, 검증한 기존 에피소드의 지표/해시, 실행 영수증, 설정과 스크립트를 저장한다. 원시 trace·모델·GPU 로그는 기존 `.gitignore`에 따라 로컬에 보존한다.

- 감사: `artifacts/acd-qwen3-8b-20261204/episode_audit.json`
- 새 평가 계획/자원 보류/정리: `research_outputs/acd-qwen3-8b-20261204-final/`
- 모델 파일 검증/CPU 검사 XML: `research_outputs/acd-qwen3-8b-20261204/`

```bash
# GPU를 사용하지 않고 기존 에피소드 재검증 (새 출력 파일 필요)
python3 scripts/audit_acd_evaluations.py --output research_outputs/acd-audit-new.json

# 빈 GPU에서 같은 계획을 실행/재개. 빈 GPU가 없으면 보류 기록 후 exit 2.
.venv/bin/python scripts/run_acd_qwen_matrix.py \
  --output research_outputs/acd-qwen3-8b-20261204-final --execute --resume

# 이번 변경의 검증: 8 passed (실제 Qwen 성능 검사가 아님)
.venv/bin/python -m pytest research_tests/test_acd_evaluation_audit.py -q
```

실행기는 유휴 GPU를 재확인하고 하나의 서버로 20회를 순차 평가한다. 결과와 중단 상태를 저장하며 정상 종료·예외·TERM에서 등록한 자기 서버/worker만 정리한다. GPU가 비기를 기다리는 백그라운드 작업은 등록하지 않았다.
