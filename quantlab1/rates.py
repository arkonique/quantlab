"""Parse shell cost settings in one transaction. SDK rates keep their documented units."""
from dataclasses import replace
import math
import sys

from .arguments import COST_FIELDS, Problem
from .console import style, colors
from .research import Costs


def warn(message):
    print(style("warning", "warn", colors(sys.stderr)), message, file=sys.stderr)


def number(token, name):
    try:
        value = float(token)
        if math.isfinite(value):
            return value
    except ValueError:
        pass
    raise Problem(f"Invalid {name} value '{token}'", "Enter a finite number.", token)


def fraction(token, name, *, bare="percent", scale=1):
    """Percent and bps suffixes override the historical unit of each command."""
    token = token.lower()
    unit = "%" if token.endswith("%") else "bps" if token.endswith("bps") else ""
    try:
        value = number(token.removesuffix(unit), name)
    except Problem:
        raise Problem(f"Invalid {name} rate '{token}'", f"Try {name} 6% or {name} 600bps.", token)
    if unit:
        divisor = 100 if unit=="%" else 10000
        return value*(scale/divisor) if scale!=1 else value/divisor
    divisor = {"percent":100,"bps":10000,"fraction":1}[bare]
    result = value/divisor
    warn(f"{name} {token} has no % sign. Using {result*100:g}%"
         + (" (legacy basis points)." if bare=="bps" else " (legacy fraction)." if bare=="fraction" else ".")
         + f" Write {result*100:g}% to make the unit explicit.")
    return value*(scale/divisor) if scale!=1 else result


def settings(current, cmd, args):
    if cmd=="margin":
        if args and args[0].lower()=="maintenance":
            args = args[1:]
        if len(args)>1:
            raise Problem("Unknown margin setting", "Try margin maintenance 25%.",args[0])
        cmd = "maintenance"
    if not args:
        return current
    positional = False
    if cmd!="costs":
        pairs = [(cmd,args[0])]
    elif args[0].lower()=="reset":
        if len(args)!=1:
            raise Problem("Unexpected arguments after costs reset", "Run costs reset on its own.",args[1])
        return Costs()
    elif "=" in args[0]:
        if any("=" not in a for a in args):
            raise Problem("Incomplete cost setting", "Use costs fee=1 borrow=2% interest=6%.")
        pairs = [a.split("=",1) for a in args]
    elif args[0].lower() in COST_FIELDS:
        if len(args)!=2:
            raise Problem("Expected a setting and its value","Try costs interest 6%.")
        pairs = [args]
    else:
        positional = True
        pairs = list(zip(COST_FIELDS,args))
        if len(args)==3:
            current = replace(current,commission=0)
    changes = {}
    for field,token in pairs:
        field = field.lower()
        if field not in COST_FIELDS or field in changes:
            raise Problem(f"Unknown or repeated setting '{field}'","Use each name once. Choose "+", ".join(COST_FIELDS)+".",field)
        if field in ("fee","leverage"):
            if token.lower().endswith(("%","bps")):
                example = "fee 1.50" if field=="fee" else "leverage 3"
                raise Problem(f"{field} expects a number without a rate suffix",f"Try {example}.",token)
            value = number(token,field)
        elif field in ("spread","slippage","commission"):
            value = fraction(token,field,bare="bps" if positional else "percent",scale=10000)
        else:
            value = fraction(token,field)
        if value<0:
            raise Problem(f"{field.title()} cannot be negative","Enter a nonnegative value.",token)
        changes[field] = value
    updated = replace(current,**changes)
    if updated.leverage*updated.maintenance>1:
        warn(f"Maintenance limits new exposure to {1/updated.maintenance:g}x equity before fees.")
    return updated


def summary(costs):
    return {"Fee per fill":f"{costs.fee:g}", "Slippage":f"{costs.slippage/100:g}%",
            "Full spread":f"{costs.spread/100:g}%", "Commission":f"{costs.commission/100:g}%",
            "Annual interest":f"{costs.interest*100:g}%", "Annual borrow":f"{costs.borrow*100:g}%",
            "Leverage":f"{costs.leverage:g}x", "Maintenance":f"{costs.maintenance*100:g}%"}
