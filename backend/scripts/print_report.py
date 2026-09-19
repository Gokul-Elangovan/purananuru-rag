import json

def main():
    try:
        with open('backend/reports/hybrid_retrieval_evaluation_report.json', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Report not found.")
        return

    with open("backend/reports/tamil_casual_summary.txt", "w", encoding="utf-8") as out:
        out.write("Passed (Top 1) - Exact Match Found Immediately:\n")
        for q in data.get('questions', []):
            if q['category'] == 'Tamil Casual':
                if q['recall_at_1']:
                    out.write(f"[PASSED] [{q['question_id']}] {q['question']}\n")

        out.write("\nPassed (Top 50) - Present in Candidate Pool (Needs Phase 6 Reranker to reach Rank 1):\n")
        for q in data.get('questions', []):
            if q['category'] == 'Tamil Casual':
                if q['recall_at_50'] and not q['recall_at_1']:
                    expected = q['expected_verses'][0] if q['expected_verses'] else 'N/A'
                    top = q['retrieved_verses'][0] if q['retrieved_verses'] else 'N/A'
                    out.write(f"[PARTIAL] [{q['question_id']}] {q['question']}\n")
                    out.write(f"   Reason: Lexical search found related words in candidate pool, but couldn't surface it to Rank #1 (Expected Verse {expected}, Top result was Verse {top}).\n")

        out.write("\nFailed - Not Found in Top 50 (Needs Dense Vectors):\n")
        for q in data.get('questions', []):
            if q['category'] == 'Tamil Casual':
                if not q['recall_at_50']:
                    expected = q['expected_verses'][0] if q['expected_verses'] else 'N/A'
                    out.write(f"[FAILED] [{q['question_id']}] {q['question']}\n")
                    out.write(f"   Reason: Colloquial wording has no exact keyword overlap with classical Tamil text (Expected Verse {expected}).\n")

if __name__ == '__main__':
    main()
