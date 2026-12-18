class VSRStatus:
    """Placeholder boundary for a separately selected pretrained visual speech model."""
    message_text = (
        "Not connected yet. Current video module extracts approximate mouth-region "
        "frames only. A pretrained visual speech recognition model, compatible weights, "
        "language support and evaluation set are required to decode silent speech."
    )

    @classmethod
    def message(cls):
        return cls.message_text
