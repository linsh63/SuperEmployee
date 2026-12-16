"""Explicit denominators and identifier-safe claim scoring."""
LABELS=('review','no_review','needs_context')


def record_metrics(reference,predictions):
    if set(reference)!=set(predictions) or not reference:raise ValueError('Missing or extra predictions')
    matrix={label:{p:0 for p in (*LABELS,'invalid','failed')} for label in LABELS}
    for key,expected in reference.items():
        prediction=predictions[key]
        if expected not in matrix or prediction not in matrix[expected]:raise ValueError('Invalid action')
        matrix[expected][prediction]+=1
    positives=sum(matrix['review'].values());negatives=sum(matrix['no_review'].values())
    uncertain=sum(matrix['needs_context'].values());tp=matrix['review']['review']
    sent=sum(row['review'] for row in matrix.values());fp=matrix['no_review']['review']
    return {'planned':len(reference),'correct':sum(matrix[k][k] for k in LABELS),'confusion':matrix,
            'review_tp':tp,'predicted_review':sent,'review_precision':tp/sent if sent else None,
            'review_recall':tp/positives if positives else None,'no_review_false_positive':fp,
            'false_positive_rate':fp/negatives if negatives else None,
            'resolved_subset':{'count':positives+negatives,'precision':tp/(tp+fp) if tp+fp else None},
            'needs_context':{'count':uncertain,'correct':matrix['needs_context']['needs_context'],
                             'forced_review':matrix['needs_context']['review'],
                             'missed':uncertain-matrix['needs_context']['needs_context']},
            'failed':sum(row['failed'] for row in matrix.values()),
            'invalid':sum(row['invalid'] for row in matrix.values())}


def quality_units(values,reference,*,review_only=True):
    index={unit.get('unit_id',str(i)):i for i,unit in enumerate(reference['units'])}
    result=[]
    for value in values:
        if type(value) is int:position=value
        elif isinstance(value,str) and value in index:position=index[value]
        else:raise ValueError('Unknown reference unit')
        if not 0<=position<len(reference['units']):raise ValueError('Invalid reference index')
        if review_only and reference['units'][position]['admission']!='review':raise ValueError('Non-review unit covered')
        result.append(position)
    return sorted(set(result))
