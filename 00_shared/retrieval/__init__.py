"""retrieval — the Retrieve stage: chunk, embed (light + dense), store, fuse.

This subpackage is the empirical heart of the repo's headline lesson: dense and
lexical retrieval fail on *opposite* query shapes, so the engineering skill is
picking (or fusing) the right one per query — demonstrated on a corpus with
planted collisions. See spec §3.3.
"""
