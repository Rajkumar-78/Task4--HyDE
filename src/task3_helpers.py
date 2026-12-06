def rewrite_query(question):
    q=question.strip()
    expansions={"wfh":"work from home","pto":"paid time off","sl":"sick leave"}
    for short,long in expansions.items():
        q=q.replace(short,long).replace(short.upper(),long)
    return list(dict.fromkeys([q,"company policy about "+q,"employee handbook rules for "+q]))[:3]

def rrf(rankings,k=60):
    scores={}
    for ranking in rankings:
        for rank,doc in enumerate(ranking,1):
            scores[doc]=scores.get(doc,0)+1/(k+rank)
    return [doc for doc,_ in sorted(scores.items(),key=lambda x:x[1],reverse=True)]
