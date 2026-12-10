from .context import ContextWindow, context_count


def histogram(alphabet, order, streams):
    # Streams are consecutive pieces of one symbol stream: the history window
    # chains across piece boundaries, so splitting the data changes nothing.
    counts = [[0] * alphabet.size for _ in range(context_count(alphabet.size, order))]
    window = ContextWindow(alphabet.size, order)
    for stream in streams:
        for symbol in stream:
            counts[window.id][alphabet.validate(symbol)] += 1
            window.push(symbol)
    return tuple(map(tuple, counts))
