# orc-mini-gpt

벡터와 임베딩에서 출발해 Word2Vec, 자동 미분, 토크나이저, 미니 GPT를 직접 만들고 MacBook CPU에서 학습시키는 프로젝트입니다. 단계별 설명과 측정 결과는 위키의 [Mini GPT From Scratch 커리큘럼](https://wiki.orchwang.dev/2026/11/17/mini-gpt-from-scratch-curriculum.html)에 있습니다.

| 폴더 | 내용 |
| --- | --- |
| `ts/` | 1~3단계와 표·그래프 생성. TypeScript, 런타임 의존성 없음 |
| `py/` | 4~8단계. Python 3.13, PyTorch CPU |
| `results/` | 실행 결과(JSON, 로그)와 거기서 생성한 표(`.md`), 그래프(`.svg`) |
| `corpus/` | 학습에 쓰는 글 434편의 본문(`documents.jsonl`, 6.1MB) |
| `data/`, `checkpoints/` | 토큰 파일과 모델 파일. 저장소에 넣지 않으며 아래 명령으로 만듭니다 |

## 준비

Node 22.18 이상과 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
(cd ts && npm ci)
(cd py && uv sync)
```

## 테스트

```bash
(cd ts && npm test && npm run typecheck)
(cd py && uv run pytest)
```

## 실행

코퍼스가 저장소에 들어 있어 따로 받을 것이 없습니다.

```bash
cd ts
npm run stage1
npm run stage2                         # 설정 이름을 붙이면 그 실험만 다시 실행
npm run stage3

cd ../py
uv run python -m minigpt.stage4        # 토크나이저, data/*.bin
uv run python -m minigpt.stage5        # 학습 전 모델 검사
uv run python -m minigpt.sizing        # 모델 크기별 스텝 시간
uv run python -m minigpt.train main --steps 9000 --output stage6/main.json
uv run python -m minigpt.stage6        # 새 프로세스에서 재현 확인
uv run python -m minigpt.train dropout --steps 9000 --dropout 0.2 --output stage7/dropout.json
uv run python -m minigpt.train quarter --steps 9000 --data-share 0.25 --output stage7/quarter.json
uv run python -m minigpt.train small --steps 9000 --layers 2 --width 128 --output stage7/small.json
uv run python -m minigpt.stage7        # 최저점과 마지막 체크포인트 비교
uv run python -m minigpt.stage8        # 생성 설정 비교 (stage8 main은 기준 모델로 비교)

cd ../ts
npm run report                         # results/의 JSON으로 표와 그래프 생성
```

학습은 `--max-seconds`(기본 1,300초)를 넘으면 `checkpoints/<이름>/last.pt`에 저장하고 멈춥니다. 같은 명령을 다시 실행하면 이어서 학습합니다.

## 코퍼스

`corpus/documents.jsonl`은 [Orc Hwang's Wiki](https://wiki.orchwang.dev)의 글 434편에서 코드, 표, 그림, 링크 목록, 제목 줄을 빼고 본문만 남긴 파일입니다. 2026-12-01 시점의 내용(위키 커밋 `90f50dd`)이고, `results/`의 모든 측정은 이 파일로 했습니다.

다른 글로 실험하려면 Markdown 파일이 있는 폴더를 넘깁니다. 이 명령은 `corpus/documents.jsonl`을 덮어씁니다.

```bash
cd ts
npm run corpus -- <Markdown 폴더>
```

## 라이선스

코드는 [MIT 라이선스](LICENSE)로 배포합니다. `corpus/`에 들어 있는 위키 글 본문은 MIT 라이선스에 포함되지 않으며, 저작권은 원저작자에게 있습니다.
