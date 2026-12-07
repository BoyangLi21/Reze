"""The rating prompt and parser for the continuous Direct baseline."""
import json
import re

def grade_prompt(query,n):
    return (f'This video is divided into {n} consecutive 2-second bins, ordered from earliest to latest. '
            f'Bin i covers [2*i, 2*(i+1)) seconds, with i starting at 0.\nQuery: {query}\n'
            'Rate the relevance of EACH bin to the COMPLETE query using 0=unrelated, 1=weak, '
            '2=moderate, 3=good, 4=very good. Judge each bin at its own time position. '
            f'Output ONLY one JSON array of exactly {n} single-digit ratings, in chronological order. '
            'Do not output bin indices, timestamps, or explanations.')

def parse_grade_positions(raw,token_ids,label_ids,n):
    if not re.fullmatch(r'\s*\[\s*[0-4](?:\s*,\s*[0-4])*\s*\]\s*',raw):
        return None
    values=json.loads(raw)
    positions=[j for j,k in enumerate(token_ids) if k in label_ids]
    if len(values)!=n or len(positions)!=n:return None
    if [label_ids.index(token_ids[j]) for j in positions]!=values:return None
    return positions
