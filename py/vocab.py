import json, sys
from homr.transformer.vocabulary import Vocabulary, EncodedSymbol
v = Vocabulary()
out = {k: getattr(v, k) for k in ['rhythm', 'lift', 'articulation', 'pitch', 'slur', 'position']}
d = {}
for r in v.rhythm:
    if r.startswith(('note', 'rest')):
        s = EncodedSymbol(r); x = s.get_duration()
        d[r] = {'fraction': str(x.fraction), 'kern': x.kern, 'dots': x.dots, 'actual': x.actual_notes, 'untuplet': s.remove_tuplet().rhythm}
out['durations'] = d
json.dump(out, open(sys.argv[1], 'w'))
