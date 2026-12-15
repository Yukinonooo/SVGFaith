"""SVGFaith-Score reference implementation."""

from svgfaith.aggregate import unique_ancestor_score

__all__ = ["SVGFaith", "unique_ancestor_score"]


def __getattr__(name):
    # Keep score-file evaluation independent of inference dependencies.
    if name == "SVGFaith":
        from svgfaith.infer import SVGFaith
        return SVGFaith
    raise AttributeError(name)
