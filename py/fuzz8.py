# Random voices through homr's MusicXML writer, for comparing with the port: python -I fuzz8.py <out.jsonl> <count> <seed>
import sys, json, random, io, contextlib
import xml.etree.ElementTree as ET
from homr.transformer.vocabulary import EncodedSymbol, Vocabulary
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml

out, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rnd = random.Random(seed)
v = Vocabulary()
rh = [r for r in v.rhythm if r not in ('PAD', 'BOS', 'EOS', 'chord')]
notes = [r for r in rh if r.startswith('note')]
rests = [r for r in rh if r.startswith('rest') and not r.endswith('m')]
other = [r for r in rh if not r.startswith(('note', 'rest'))] + ['measureRest', 'newline', 'rest_2m', 'rest_5m']
pitches = [p for p in v.pitch if p not in ('.', '_')]
arts = list(v.articulation)
slurs = list(v.slur)
lifts = list(v.lift)

def pos(lower):
    return rnd.choice(['lower', 'lower2'] if lower else ['upper', 'upper2'])

def note(two, common):
    lower = two and rnd.random() < 0.5
    r = rnd.choice(common if rnd.random() < 0.995 else notes)
    p = rnd.choice(pitches) if rnd.random() > 0.01 else '.'
    return EncodedSymbol(r, p, rnd.choice(['.', '.', '.', '#', 'b', 'N', '_']) if rnd.random() < 0.9 else rnd.choice(lifts),
                         '.' if rnd.random() < 0.8 else rnd.choice(arts), '.' if rnd.random() < 0.6 else rnd.choice(slurs), pos(lower))

def tsig():
    t = rnd.choice([r for r in rh if r.startswith('timeSignature')])
    return t if rnd.random() < 0.3 else t.replace('/', f'{rnd.choice([2, 3, 4, 5, 6, 7, 9, 12])}/')

def voice():
    two = rnd.random() < 0.6
    pool = ['note_1', 'note_2', 'note_4', 'note_8', 'note_16', 'note_32', 'note_64', 'note_2.', 'note_4.', 'note_8.', 'note_16.', 'note_4..', 'note_12', 'note_6', 'note_24', 'note_48', 'note_8G', 'note_16G', 'note_32G', 'note_0', 'note_3', 'note_20']
    common = rnd.sample(pool, 5) + ['note_8', 'note_4', 'note_16', 'note_2', 'note_12']
    syms = []
    if rnd.random() < 0.8:
        syms.append(EncodedSymbol(rnd.choice(['clef_G2', 'clef_F4', 'clef_G2_8vb'] if 'clef_G2_8vb' in v.rhythm else ['clef_G2', 'clef_F4']), position='upper'))
        if two: syms.append(EncodedSymbol('clef_F4', position='lower'))
    if rnd.random() < 0.6: syms.append(EncodedSymbol(f'keySignature_{rnd.randint(-7, 7)}'))
    if rnd.random() < 0.7: syms.append(EncodedSymbol(tsig()))
    for _ in range(rnd.randint(5, 90)):
        x = rnd.random()
        if x < 0.55:
            syms.append(note(two, common))
            while rnd.random() < 0.35:
                syms.append(EncodedSymbol('chord'))
                syms.append(note(two, common))
        elif x < 0.65:
            r = rnd.choice(rests if rnd.random() < 0.02 else ['rest_4', 'rest_8', 'rest_2', 'rest_1', 'rest_16'])
            syms.append(EncodedSymbol(r, '.', '.', '.', '.', pos(two and rnd.random() < 0.5)))
            if rnd.random() < 0.2:
                syms.append(EncodedSymbol('chord')); syms.append(note(two, common))
        elif x < 0.85:
            syms.append(EncodedSymbol(rnd.choice(['barline'] * 6 + ['doublebarline', 'bolddoublebarline', 'repeatStart', 'repeatEnd', 'repeatEndStart'])))
        else:
            r = rnd.choice(other)
            if r.startswith('timeSignature'): r = tsig()
            p = pos(two and rnd.random() < 0.5) if r.startswith(('clef', 'dynamic', 'octaveShift')) else '.'
            a = rnd.choice([a for a in arts if a.startswith('dynamic')] or ['.']) if r.startswith('dynamic') and rnd.random() < 0.3 else '.'
            syms.append(EncodedSymbol(r, '.', '.', a, '.', p))
            if rnd.random() < 0.15:
                syms.append(EncodedSymbol('chord')); syms.append(note(two, common))
    if rnd.random() < 0.7: syms.append(EncodedSymbol('newline'))
    for s in syms:
        if rnd.random() < 0.5: s.image_coordinates = (rnd.uniform(0, 3000), rnd.uniform(0, 4000))
    return syms

def sym(s):
    ic = getattr(s, 'image_coordinates', None)
    return {'r': s.rhythm, 'p': s.pitch, 'l': s.lift, 'a': s.articulation, 's': s.slur, 'pos': s.position, 'ic': None if ic is None else list(ic)}

with open(out, 'w') as f:
    for i in range(count):
        voices = [voice() for _ in range(rnd.choice([1, 1, 2, 3]))]
        rec = {'voices': [[sym(s) for s in v_] for v_ in voices]}
        # the writer takes voices as they come out of parse_staffs: no 'chord' tokens there, chords are grouped later
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                xml = generate_xml(XmlGeneratorArguments(), voices, '')
            buf = io.StringIO()
            ET.ElementTree(xml).write(buf, encoding='unicode', xml_declaration=True)
            rec['xml'] = buf.getvalue()
        except Exception as e:
            rec['error'] = f'{type(e).__name__}: {e}'
        f.write(json.dumps(rec) + '\n')
