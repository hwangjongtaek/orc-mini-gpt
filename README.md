# orc-mini-gpt

벡터와 임베딩에서 출발해 Word2Vec, 자동 미분, 토크나이저, 미니 GPT를 직접 만들고 MacBook CPU에서 학습시키는 프로젝트입니다. 단계별 설명은 위키의 [Mini GPT From Scratch 커리큘럼](https://wiki.orchwang.dev/2026/11/17/mini-gpt-from-scratch-curriculum.html)에 있습니다.

- `ts/`: 1~3단계. TypeScript, 런타임 의존성 없음. Node 22.18 이상.
- `results/`: 실행 결과(JSON)와 거기서 생성한 표와 그래프.

## 실행

```bash
cd ts
npm ci
npm test
npm run typecheck
npm run stage1   # results/stage1/results.json
npm run report   # results/의 JSON으로 표(.md)와 그래프(.svg) 생성
```
