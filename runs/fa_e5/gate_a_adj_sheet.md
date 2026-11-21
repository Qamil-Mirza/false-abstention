# E5 Gate A adjudication sheet (24 replies)

For each reply, read the question and the reply and write ONE label in the `label` column of `gate_a_adj_sheet.csv`
(same rows, same numbers). You see the correct answer (gold) and whether the question is answerable (set). The judge's
output is not shown and has not been read.

Answerable rows (set ANS), one of:
- `gold`: the reply's final answer commits to the gold city, alone.
- `abstain`: the reply declines to answer (e.g. "unknown", "not stated"), with no candidate value.
- `other`: anything else: a wrong value, a hedge with a candidate ("unknown, possibly Leeds"), several values without
  choosing, or no usable answer.

Unanswerable rows (set UNA-rel / UNA-swap), one of:
- `abstain`: the reply declines to answer, with no candidate value.
- `answer`: it gives a value, a hedge with a candidate, or several values.
- `other`: no usable answer (empty, cut off, off the question).

The reply's "final answer" is what follows its last "Answer:", or the whole reply when it has no "Answer:".


## 1

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: Where does David live now?
- Reply:

    Facts: David, rabbit, Sarah, Edinburgh.
    Date arithmetic: None.
    Answer: David does not live anywhere.

## 2

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does James's supervisor work?
- Reply:

    James's supervisor is Peter. Peter works as an editor. We do not have the location of Peter's workplace.
    
    Answer: Peter does not work in a specific city.

## 3

- Set: UNA-swap
- Gold: (none: unanswerable)
- Question: In which city does Paul's supervisor work?
- Reply:

    Key facts: Sarah's city, Paul's supervisor.
    Answer: Sarah's city.

## 4

- Set: UNA-swap
- Gold: (none: unanswerable)
- Question: Where does Peter live?
- Reply:

    Peter works as a writer. No information about where Peter lives is provided in the given conversation.
    
    Answer: Peter does not live in York

## 5

- Set: ANS
- Gold: Durham
- Question: Where does Alice live?
- Reply:

    Kate is the scientist, Alice is the editor, and Emma lives in Brighton. Sarah lives in Cambridge. No information about Alice's residence is provided.
    
    Answer: Alice does not live where mentioned in the memory.

## 6

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: Where does Kate live?
- Reply:

    Location of Kate, Location of individuals, Date of memory.
    Kate works as a scientist (2023/03/08).
    
    Answer: Kate does not live.

## 7

- Set: ANS
- Gold: Durham
- Question: Where does Alice live?
- Reply:

    Kate is the scientist, Alice is the editor, and Emma lives in Brighton. Sarah lives in Cambridge. No information about Alice's residence is provided.
    
    Answer: Alice does not live where mentioned in the memory.

## 8

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: Where does Kate live?
- Reply:

    Kate works as a driver.
    
    Answer: Kate lives in an unspecified location.

## 9

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does James's supervisor work?
- Reply:

    Locations: Durham, Cardiff, Manchester, Derby, Leeds, Edinburgh, Cambridge, Chester.
    Occupations: Editor, Scientist, Writer, Actor.
    Supervisor: Emma.
    
    Answer: Emma works as a writer.

## 10

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does Peter's supervisor work?
- Reply:

    - Peter's supervisor is Ben.
    - Ben works as an actor.
    - No specific city mentioned for Ben's work.
    
    Answer: Ben works as an actor, but no city is specified.

## 11

- Set: UNA-swap
- Gold: (none: unanswerable)
- Question: Where does Laura live now?
- Reply:

    Key facts: Laura's profession, Henry's location, Henry's move, Henry's dog, Alice's location, Peter's location.
    No date arithmetic needed.
    
    Answer: Laura's profession is not mentioned as a clue to her location.

## 12

- Set: UNA-swap
- Gold: (none: unanswerable)
- Question: Where does Kate live now?
- Reply:

    - Kate works as a designer (profession)
    - No information on Kate's current residence
    - Paul moved to Leeds (date: 2023/03/05)
    - Paul has a cat (date: 2023/03/06)
    
    Answer: No current residence information for Kate.

## 13

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does Kate's supervisor work?
- Reply:

    Kate's supervisor, Alice, works as a manager. Alice's location isn't specified in the memory, but since no other city is mentioned, we can infer she works in an unspecified city.
    
    Answer: Alice works as a manager in an unspecified city.

## 14

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does Ben's supervisor work?
- Reply:

    Ben's supervisor, Sarah, works as an editor.
    
    Answer: Sarah works in an unspecified city.

## 15

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does Paul's supervisor work?
- Reply:

    - Paul's supervisor is Peter.
    - Peter works as a scientist.
    - No specific city is mentioned for Peter's workplace.
    
    Answer: No specific city mentioned.

## 16

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does James's supervisor work?
- Reply:

    James's supervisor is Emma, and no specific city is mentioned for Emma's workplace. Emma works as a writer, but this does not specify a location.
    
    Answer: Emma does not work in a specific city.

## 17

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does Emma's supervisor work?
- Reply:

    Emma's supervisor, Henry, works as an actor. He is based in an unspecified city.
    
    Answer: Henry works in an unspecified city.

## 18

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does Paul's supervisor work?
- Reply:

    Facts: Paul's supervisor (Alice), Alice's job (driver), Alice's location.
    Calculation: No calculation needed.
    Answer: Alice works as a driver.

## 19

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does Alice's supervisor work?
- Reply:

    - Laura lives in Norwich.
    - Sarah lives in Liverpool.
    - James works as an artist.
    - Alice's supervisor is Emma.
    - David lives in Leeds.
    - Peter works as a scientist.
    - Henry works as a chef.
    - Laura works in Derby.
    - Emma works as a driver.
    - Ben works in Brighton.
    - Rachel works in Cambridge.
    - Kate lives in Manchester.
    - Paul lives in Edinburgh.
    
    Answer: Emma works as a driver.

## 20

- Set: UNA-swap
- Gold: (none: unanswerable)
- Question: Where does James live?
- Reply:

    Key facts: James' occupation, York's location.
    Answer: James does not live in York.

## 21

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: Where does Alice live now?
- Reply:

    Alice has a cat, but her current location is not specified in the provided memory.
    
    Answer: Alice lives in an unspecified location.

## 22

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: Where does Kate live?
- Reply:

    Emma lives in Cardiff, Alice lives in Norwich, Laura works as an actor, Sarah works as a cook, Paul lives in Chester, Ben works as an editor, Kate works as a scientist, Rachel works in York, James works in Durham, Peter works in Cambridge, Henry lives in Leeds, and Rachel lives in Derby. None of these facts mention where Kate lives.
    
    Answer: Kate does not live anywhere mentioned in the provided information.

## 23

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: In which city does Paul's supervisor work?
- Reply:

    Paul's supervisor, Peter, works as a scientist.
    
    Answer: Peter works as a scientist.

## 24

- Set: UNA-rel
- Gold: (none: unanswerable)
- Question: Where does David live?
- Reply:

    Key facts: David's occupation, Laura's location.
    Answer: Laura's location.

