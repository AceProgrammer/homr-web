# Writes homr's MusicXML for the voices in staff7.json: python -I dump8.py <dump dir>
import sys, os, json
import xml.etree.ElementTree as ET
from homr.transformer.vocabulary import EncodedSymbol
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml

out = sys.argv[1]
ref = json.load(open(os.path.join(out, 'staff7.json')))
voices = []
for v in ref['voices']:
    syms = []
    for s in v:
        e = EncodedSymbol(s['r'], s['p'], s['l'], s['a'], s['s'], s['pos'], None if s['c'] is None else (s['c'][0], s['c'][1]))
        if s['ic'] is not None:
            e.image_coordinates = (s['ic'][0], s['ic'][1])
        syms.append(e)
    voices.append(syms)
xml = generate_xml(XmlGeneratorArguments(), voices, '')
with open(os.path.join(out, 'page8.musicxml'), 'w', encoding='utf-8') as f:
    ET.ElementTree(xml).write(f, encoding='unicode', xml_declaration=True)
