"""Verify CDC Stacks issue, original publication and printed edition dates before use."""
from supplement import *
import editions

DATED_FILE=NOTES/"editions.json"
CATALOGUE=CODE/"later_editions.json"


def edition_files():
    return patch.multiple(editions,INDEX=CATALOGUE,RAW=LATER_RAW,STACKS=DATED_FILE,items=items)


def vintage():
    with edition_files(),use():
        yield from editions.weekly()


if __name__=="__main__":
    with edition_files(),use():editions.recover()
