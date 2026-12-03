"""Ordered physical quantities and finite dimensions for the induction workbench."""

from math import isfinite
import re


class Invalid(ValueError):
    """The original capture or operator setting has invalid physical support."""


def table(value,label):
    if type(value) is not dict:
        raise Invalid(f'{label} must be a collection of named measured fields.')
    return value


def sequence(value,label,minimum,maximum):
    if not isinstance(value,(list,tuple)) or not minimum<=len(value)<=maximum:
        raise Invalid(f'{label} requires {minimum}–{maximum} recorded values.')
    return value


def real(value,label,minimum,maximum):
    if type(value) not in (float,int) or not isfinite(value) or not minimum<=value<=maximum:
        raise Invalid(f'{label} must be a finite physical value from {minimum:g} to {maximum:g}.')
    return float(value)


def integer(value,label,minimum,maximum):
    if type(value)!=int or not minimum<=value<=maximum:
        raise Invalid(f'{label} must be a whole number from {minimum:d} to {maximum:d}.')
    return value


def choice(value,label,accepted):
    if not isinstance(value,str) or value not in accepted:
        raise Invalid(f'{label} must use a recorded choice from {", ".join(accepted)}.')
    return value


def truth(value,label):
    if type(value) is not bool:
        raise Invalid(f'{label} needs a true or false original state.')
    return value


IDENTITY=re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,71}$')


def key(value,label):
    if not isinstance(value,str) or not IDENTITY.fullmatch(value):
        raise Invalid(f'{label} must be a short recorded identity without spaces.')
    return value


def caption(value,label,limit=220):
    if not isinstance(value,str) or not value.strip() or len(value)>limit or any(ord(c)<32 for c in value):
        raise Invalid(f'{label} needs ordinary text with at most {limit} characters.')
    return value.strip()


def unique(keys,label):
    if len(set(keys))!=len(keys):
        raise Invalid(f'{label} includes duplicate source identities.')
    return keys


def display_pair(value,label,lo,hi):
    return tuple(real(v,label,lo,hi) for v in sequence(value,label,2,2))


def ordered(values,label):
    if any(a>=b for a,b in zip(values,values[1:])):
        raise Invalid(f'{label} needs its actual ascending original sample order.')
    return values


def setting_fields(raw,known,operation):
    values=table(raw or {},operation)
    unrecognized=set(values)-set(known)
    if unrecognized:
        raise Invalid(f'{operation} has unsupported options: {", ".join(sorted(unrecognized))}.')
    return values


def scale_title(v,unit):
    return f'{v:g} {unit}'
