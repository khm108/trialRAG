# per_dataset: 데이터셋별로 몇개 평가할지
# k: 검색할 문서 개수
# max_rounds: Consolidation 최대 라운드 수
# model: 사용할 모델 종류
# provider: api 사용할 때 설정 (openai)
# verbose: 상세 출력 여부
# max_tokens: 모델 최대 토큰 수
# temperature: 모델 생성 다양성 조절

python -m scripts.run_astute_baseline \
  --per_dataset 3 \
  --k 10 \
  --max_rounds 2 \
  --model "gpt-4o-mini" \
  --provider "openai" \
  --verbose true \
  --max_tokens 1024 \
  --temperature 0