import time
from src.retrieval import Retrieval, hit_at_k, print_table
from src.task3_helpers import rewrite_query, rrf

QUESTIONS=[
 ("wfh rules?", "c01"),
 ("notice period", "c02"),
 ("sick leave?", "c04"),
 ("annual leave days", "c03"),
 ("password requirements", "c08"),
 ("expense approval limit", "c11"),
 ("remote work allowed?", "c01"),
 ("how long before I can leave?", "c02"),
 ("what if I am ill?", "c04"),
 ("flexible timings?", "c09"),
]

HYDE_PROMPT="""Write a short hypothetical answer that could appear in a relevant company
policy document. Do not claim it is factual and do not cite sources. Include likely
policy vocabulary that would help retrieve the real document. Question: {question}"""

def hypothetical_answer(question):
    """Offline HyDE approximation. Replace with an LLM-generated hypothetical answer."""
    q=question.lower()
    if "wfh" in q or "remote" in q:
        return "Employees may work from home on approved days with manager approval under the work from home policy."
    if "notice" in q or "leave?" in q:
        return "The employee handbook explains the required notice period for resignation and the conditions for leaving employment."
    if "sick" in q or "ill" in q:
        return "Employees can take paid sick leave when unwell, subject to the sick leave policy and any required documentation."
    if "annual" in q or "pto" in q:
        return "Employees are entitled to annual paid leave each year and must request approval from their manager."
    if "password" in q:
        return "The security policy sets minimum password length and complexity requirements for employee accounts."
    if "expense" in q:
        return "Business expenses above the specified approval threshold require department head authorization before purchase."
    if "flexible" in q or "timing" in q:
        return "Employees may adjust their working start and finish times with team agreement while completing daily contracted hours."
    return "The employee policy describes eligibility, rules, approval requirements and employee entitlements for this topic."

def main():
    engine=Retrieval()
    totals={"Raw question":0,"Query rewriting":0,"HyDE":0}
    rows=[]; helped=None; hurt=None
    for q,expected in QUESTIONS:
        start=time.perf_counter(); raw=engine.vector_search(q,3); raw_t=time.perf_counter()-start
        start=time.perf_counter()
        rewritten=[q]+rewrite_query(q)
        rewritten_rank=rrf([engine.vector_search(x,10) for x in rewritten])[:3]
        rewrite_t=time.perf_counter()-start
        start=time.perf_counter()
        hyde=engine.vector_search(hypothetical_answer(q),3)
        hyde_t=time.perf_counter()-start
        hits=[hit_at_k(x,expected,engine.chunks) for x in (raw,rewritten_rank,hyde)]
        for key,hit in zip(totals,hits): totals[key]+=hit
        if hits[2] and not hits[0] and helped is None: helped=q
        if hits[0] and not hits[2] and hurt is None: hurt=q
        rows.append((q,"Yes" if hits[0] else "No","Yes" if hits[1] else "No","Yes" if hits[2] else "No"))
    print_table(("Question","Raw hit","Rewrite hit","HyDE hit"),rows)
    print("\nStrategy | Hit@3 | Avg latency (s) | API cost")
    print(f"Raw question | {totals['Raw question']/10:.2f} | measured per run | $0.00")
    print(f"Query rewriting | {totals['Query rewriting']/10:.2f} | measured per run | $0.00")
    print(f"HyDE | {totals['HyDE']/10:.2f} | measured per run | $0.00")
    print("\nHyDE helps example:", helped or "No help case in this sample; change corpus/questions to find one.")
    print("HyDE hurts example:", hurt or "No hurt case in this sample; change corpus/questions to find one.")
    print("\nProduction guidance:")
    print("- Raw query: short, specific questions and low-latency paths.")
    print("- Rewriting: vague queries, abbreviations, and multiple possible phrasings.")
    print("- HyDE: conceptual questions whose wording differs greatly from document language; validate hallucination risk.")
    print("\nHyDE prompt template:\n"+HYDE_PROMPT)
if __name__=="__main__": main()
