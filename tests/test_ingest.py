from ess_assistant.ingest import chunk_documents, split_sections, split_text


def test_split_sections_tracks_heading_path():
    text = "# Policy\nintro\n## Leave\nEighteen days.\n### Carry\nUp to 45.\n## Sick\nTen days."
    sections = dict(split_sections(text))
    assert sections["Policy"] == "intro"
    assert sections["Policy > Leave"] == "Eighteen days."
    assert sections["Policy > Leave > Carry"] == "Up to 45."
    assert sections["Policy > Sick"] == "Ten days."


def test_split_text_respects_size_and_keeps_all_words():
    words = [f"w{i}" for i in range(400)]
    text = " ".join(words)
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    joined = " ".join(chunks)
    assert all(w in joined for w in words)


def test_chunks_carry_metadata_and_stable_ids():
    docs = [("leave.md", "# Leave\n## Casual\nEight days per year.", None)]
    a = chunk_documents(docs)
    b = chunk_documents(docs)
    assert [c.id for c in a] == [c.id for c in b]
    assert a[0].source == "leave.md"
    assert a[0].section == "Leave > Casual"
    assert a[0].text.startswith("Leave > Casual")


def test_sample_corpus_loads(pipeline):
    sources = {c.source for c in pipeline.retriever.by_id.values()}
    assert "leave_policy.md" in sources
    assert "README.md" not in sources
