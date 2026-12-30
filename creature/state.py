"""What a run sets anew while it runs and more than one module reads: always written state.NAME."""

ORG = None
FWD = None  # a model that predicts the next state (set only when it is used)
TPV = None  # (who sees it, colour, radius) of the fruit in the frame that run() feeds now; None at all other times
