"""Reviewed lookup tables from the published study.

Both tables are research artifacts: the authors reviewed every assignment, and
the paper (Supplementary S7) invites readers to contest individual entries and
re-run. They are data, not logic — kept here so a reviewer can read the whole
mapping in one place and diff it against the paper.
"""
from __future__ import annotations

#: Surface relation label -> relation family, per domain.
#: The extraction prompts supplied the relation vocabulary as exemplars rather
#: than a closed set, so agents produced near-synonyms; this collapses them.
RELATION_FAMILIES: dict[str, dict[str, list[str]]] = {'emotional': {'co-occurs': ['co-occurs'],
               'causes': ['causes', 'leads'],
               'contrasts': ['contrasts'],
               'transforms': ['transforms'],
               'amplifies': ['amplifies'],
               'follows/precedes': ['follows', 'precedes', 'anticipates'],
               'evokes': ['evokes']},
 'conceptual': {'evokes': ['evokes',
                           'evokes curiosity about',
                           'inspires',
                           'brings',
                           'generates',
                           'creates',
                           'drives exploration',
                           'causes',
                           'leads',
                           'contributes',
                           'emanates',
                           'transports',
                           'motivates'],
                'connects': ['connects',
                             'relates',
                             'associated',
                             'participates',
                             'coexists',
                             'accompanies',
                             'co-occurs',
                             'includes',
                             'contains',
                             'possesses',
                             'possess',
                             'remind',
                             'feels kinship'],
                'represents': ['represents',
                               'embodies',
                               'expresses',
                               'manifests',
                               'manifests through',
                               'convey',
                               'resembles',
                               'compared',
                               'evidenced',
                               'beautifies',
                               'suggests',
                               'placed'],
                'contrasts': ['contrasts', 'conflicts', 'lacks'],
                'questions': ['seeks to understand',
                              'motivates inquiry about',
                              'motivates curiosity about',
                              'desires connection',
                              'transcends',
                              'potentially used']},
 'sensory': {'combines': ['combines'],
             'evokes': ['evokes', 'suggests', 'creates'],
             'describes': ['describes', 'exhibits'],
             'contrasts': ['contrasts']}}

#: Inflectional variant -> canonical node label.
#: The prompts asked for root forms; compliance was incomplete, and these
#: fourteen pairs survived into the stable-triple set.
NODE_LEMMAS: dict[str, str] = {'curious': 'curiosity',
 'excited': 'excitement',
 'intrigued': 'intrigue',
 'interested': 'interest',
 'empathetic': 'empathy',
 'angry': 'anger',
 'nostalgic': 'nostalgia',
 'engaged': 'engagement',
 'overwhelmed': 'overwhelm',
 'rushed': 'rush',
 'masks': 'mask',
 'figures': 'figure',
 'color': 'colors',
 'darker': 'dark'}

#: Pairs that LOOK mergeable but are deliberately kept distinct.
KEPT_DISTINCT_NOTES: dict[str, str] = {
    "dark / darkness": "sensory quality vs conceptual theme - different domains",
    "figure / figures": "merged; but 'figure' vs 'traditional lion totem' are distinct referents",
    "deformed / deformities": "state vs feature; arguably mergeable, left distinct",
}


def family_lookup() -> dict[str, dict[str, str]]:
    """Flatten RELATION_FAMILIES into {domain: {label: family}}."""
    return {
        domain: {label: family for family, labels in families.items() for label in labels}
        for domain, families in RELATION_FAMILIES.items()
    }
