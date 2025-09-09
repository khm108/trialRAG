# python -m main \
#     --question "2024년 US 오픈 여자 단식 우승자는?" \
#     --llm_model gpt-4o-mini \
#     --web_top_k 3

python run_sealqa.py --hf_dataset vtllms/sealqa --hf_split test --top_n 1