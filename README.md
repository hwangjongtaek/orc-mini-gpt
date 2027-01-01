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
uv run python -m minigpt.stage4        # 토큰 파일, BPE 병합표, data/manifest.json 생성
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

`--max-seconds`는 소프트 제한입니다. 기본값은 1,300초입니다. 학습기는 평가를 마친 뒤에만 경과 시간을 확인하므로 제한을 넘길 수 있습니다. 중단할 때는 `checkpoints/<이름>/last.pt`에 저장합니다. 같은 명령을 다시 실행하면 이어서 학습합니다.

4단계는 실제로 읽은 코퍼스와 생성한 토큰·병합 파일의 해시를 `data/manifest.json`에 함께 기록합니다. 새 학습도 이 파일을 검증합니다. 코퍼스를 바꿨거나 토큰 파일이 오래돼 매니페스트가 없다면 `minigpt.stage4`를 다시 실행하세요.

학습 재개와 6~8단계 평가는 검증된 데이터 묶음을 체크포인트에 기록한 입력과 한 번 더 비교합니다. 데이터가 달라졌다면 원본 데이터로 되돌리거나 새 이름으로 학습하세요. 입력 기록이 없는 예전 체크포인트는 `minigpt.train.load`로 불러와 생성에 쓸 수 있지만, 학습 재개나 평가에는 쓸 수 없습니다. 새 실행을 평가하려면 `minigpt.stage6`, `minigpt.stage7`, `minigpt.stage8`에 새 실행 이름을 넘기세요.

`--data-share 0.25`는 학습 토큰 스트림 앞 25%를 씁니다. 마지막 문서가 중간에서 잘릴 수 있습니다. 고정 길이 손실 평가에서는 문맥 길이보다 짧은 마지막 구간을 제외합니다.

새 7~8단계 보고서의 `withinDocumentTokenMatch10`은 문서 끝 토큰을 포함하지 않는 10토큰 창 중, 실제로 사용한 학습 토큰에 한 문서 안에서 나타난 창의 비율입니다. 출력별 비율을 평균합니다. 눈에 같은 문자열도 토큰화가 다르면 일치하지 않으며, 표절을 판별하는 지표가 아닙니다. 저장소의 과거 `copied10` 결과는 문서 끝을 가로지를 수 있는 연결 토큰 스트림을 기준으로 계산했습니다.

새 8단계 보고서의 `knownWords`는 디코딩한 문자열을 공백으로 나눈 뒤, 학습 토큰에서 본 단어의 비율을 셉니다. 생성과 검증 모두 문서 끝 토큰에서 구간을 나누고, 잘렸을 수 있는 양끝의 첫 항목과 마지막 항목을 제외합니다. 학습 토큰이 문서 중간에서 끝나면 그 문서의 마지막 항목도 학습 단어 집합에서 뺍니다.

## 코퍼스

`corpus/documents.jsonl`은 [Orc Hwang's Wiki](https://wiki.orchwang.dev)의 글 434편에서 코드, 표, 그림, 링크 목록, 제목 줄을 빼고 본문만 남긴 파일입니다. 2026-12-01 시점의 내용(위키 커밋 `90f50dd`)이고, `results/`의 모든 측정은 이 파일로 했습니다.

다른 글로 실험하려면 Markdown 파일이 있는 폴더를 넘깁니다. 이 명령은 `corpus/documents.jsonl`을 덮어씁니다.

```bash
cd ts
npm run corpus -- <Markdown 폴더>
cd ../py
uv run python -m minigpt.stage4
```

토큰화한 새 코퍼스로 실험할 때는 기존 체크포인트 이름을 재사용하지 마세요.

## 라이선스

코드는 [MIT 라이선스](LICENSE)로 배포합니다. `corpus/`에 들어 있는 위키 글 본문은 MIT 라이선스에 포함되지 않으며, 저작권은 원저작자에게 있습니다.
