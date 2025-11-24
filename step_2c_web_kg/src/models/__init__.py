"""
Step 2C Data Models
"""

# Input models (from previous steps)
from .inputs import (
    QueryType,
    SearchQuery,
    Step1_2Output,
    Entity,
    Relation,
    Intent,
    Constraint,
    Step1_1Output,
    CanonicalMapping,
    Step1_3Output,
    GeoLocation,
    SessionMetadata,
    Step2CInput
)

# Search models
from .search import (
    SearchSource,
    RawSearchResult,
    ScoredSearchResult,
    SearchRound,
    SearchResults
)

# Content models
from .content import (
    DownloadStatus,
    DownloadedContent,
    ExtractedContent,
    Passage,
    PassageCollection
)

# Extraction models
from .extraction import (
    ExtractionMethod,
    ExtractedEntity,
    ExtractedRelation,
    Triple,
    PassageExtraction,
    ExtractionResults
)

# Coverage models
from .coverage import (
    EntityCoverage,
    IntentCoverage,
    RelationCoverage,
    ContextCoverage,
    CoverageAssessment,
    GapQuery,
    GapFillingPlan
)

# Web-KG models
from .web_kg import (
    NodeType,
    EdgeType,
    Mention,
    ProvenanceRecord,
    WebKGNode,
    TripleEvidence,
    WebKGEdge,
    WebKGMetadata,
    WebKG
)

# Provenance models
from .provenance import (
    SearchProvenance,
    ScoringProvenance,
    ExtractionProvenance,
    ProvenanceChain
)

__all__ = [
# Input models
'QueryType', 'SearchQuery', 'Step1_2Output',
'Entity', 'Relation', 'Intent', 'Constraint', 'Step1_1Output',
'CanonicalMapping', 'Step1_3Output',
'GeoLocation', 'SessionMetadata', 'Step2CInput',

# Search models
'SearchSource', 'RawSearchResult', 'ScoredSearchResult',
'SearchRound', 'SearchResults',

# Content models
'DownloadStatus', 'DownloadedContent', 'ExtractedContent',
'Passage', 'PassageCollection',

# Extraction models
'ExtractionMethod', 'ExtractedEntity', 'ExtractedRelation',
'Triple', 'PassageExtraction', 'ExtractionResults',

# Coverage models
'EntityCoverage', 'IntentCoverage', 'RelationCoverage', 'ContextCoverage',
'CoverageAssessment', 'GapQuery', 'GapFillingPlan',

# Web-KG models
'NodeType', 'EdgeType', 'Mention', 'ProvenanceRecord',
'WebKGNode', 'TripleEvidence', 'WebKGEdge', 'WebKGMetadata', 'WebKG',

# Provenance models
'SearchProvenance', 'ScoringProvenance', 'ExtractionProvenance', 'ProvenanceChain'
]