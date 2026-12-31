"""Which enabled language a text is written in, so it is read by a voice of that language."""

def detector(languages):
    """detect(text, own) -> language. `own`, the voice's, stays unless another is far more likely."""
    if len(languages) < 2:
        return lambda text, own: own
    from lingua import Language, LanguageDetectorBuilder  # Not loaded for a single language.
    known = {l.iso_code_639_1.name.lower(): l for l in Language.all()}
    codes = {known[code]: code for code in languages}
    model = LanguageDetectorBuilder.from_languages(*codes).with_preloaded_language_models().build()

    def detect(text, own):
        # A few letters are guesswork.
        if sum(map(str.isalpha, text)) < 12:
            return own
        # Lone surrogates (valid in JSON) would fail in lingua with an error that quotes them.
        text = text.encode("utf-8", "replace").decode()
        scores = {codes[v.language]: v.value for v in model.compute_language_confidence_values(text)}
        best = max(scores, key=scores.get)
        # All zero: a script none of the enabled languages uses.
        return best if scores[best] > 0 and scores[best] >= 3*scores[own] else own
    return detect
