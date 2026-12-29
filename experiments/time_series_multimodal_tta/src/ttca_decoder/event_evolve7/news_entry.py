"""Bootstrap from versioned source if the historical run's implementation directory was not copied."""
from pathlib import Path
import json
import os
import runpy
import sys

HERE=Path(__file__).resolve().parent
DECODER=HERE.parent
DATA=DECODER.parents[1]/"runs_timecap_ttca"
SOURCE=DATA/"timecap_event_search7_qwen35_9b_h64_b2_tok48_s2022-26"
LOCAL={"common.py":"event_small7","additions.py":"event_search7","batch_decision.py":"event_search7"}
HARDWARE={"news_vectors.py","news_writer.py","news_proof.py","news_reader.py","retrieval_train.py",
          "retrieval_infer.py","priority_news.py","preference_transfer.py","topic_factor.py","topic_read.py",
          "backfill_rank.py","backfill_read.py","learn_reask.py","reask_replay.py","lesson_fit.py",
          "edition_replay.py","edition_fit.py","open_reports.py","choice_reader.py","choice_train.py","choice_position.py",
          "question_stability.py","stable_reader.py","fresh_queries.py","dated_fit.py","dated_reader.py","position_read.py",
          "shared_judge.py","shared_fit.py","shared_reader.py","initiative.py","delegate_train.py","delegate_read.py","credit_correction.py","credit_read.py"}


def source_check():
    items=json.loads((DECODER/"search7/questions.json").read_text())
    fields=[a["file"]for a in items]
    if len(fields)!=7 or len(set(fields))!=7:raise ValueError("unexpected task list")
    files=[p for p in HERE.glob("*.py")]+[DECODER/folder/name for name,folder in LOCAL.items()]
    for p in files:compile(p.read_text(),str(p),"exec")
    for p in (DECODER/"search8/streams.json",DECODER/"event_stream7/stacks_ids.json",
              DECODER/"event_release7/later_editions.json"):
        if not json.loads(p.read_text()):raise ValueError(str(p))
    print("Checked",len(files),"modules and metadata for",len(fields),"tasks.")
    return fields


def required(fields):
    needed=[SOURCE/"preflight.csv"]+[SOURCE/"value"/(name+".json")for name in fields]
    missing=[str(p.relative_to(DATA))for p in needed if not p.is_file()]
    if missing:
        raise SystemExit("Historical training registry required under "+str(DATA)+"\n"+"\n".join(missing))
    for name,folder in LOCAL.items():
        historical=SOURCE/"implementation"/name
        if historical.is_file()and historical.read_bytes()!=(DECODER/folder/name).read_bytes():
            raise SystemExit("Unexpected version of "+str(historical))
    # The historical location is preferred. Fall back only to the versioned modules.
    for folder in dict.fromkeys(LOCAL.values()):
        sys.path.append(str(DECODER/folder))


def main(args):
    fields=source_check()
    if args==["--source-check"]:return
    required(fields)
    if args==["--imports"]:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="":raise SystemExit("Use the CPU launcher")
        import topic_compare,question_audit,news_tables,preference_transfer,evolution_audit,search_attribution
        import backfill_read,lesson_fit,lesson_audit,edition_fit,edition_report,body_value
        import open_reports,choice_reader,choice_train,choice_report,choice_position
        import question_stability,stable_reader,stable_report,fresh_queries,fresh_report,training_effects
        import dated_plan,dated_fit,dated_reader,dated_report,position_read,position_report
        import shared_judge,shared_fit,shared_reader,shared_report,syntax_fallback,initiative,initiative_policy
        import initiative_report,generation_quality,initiative_audit,delegate_train,delegate_read,delegate_report
        import quotation_history,training_exposure,credit_correction,credit_read,credit_report
        print("Imports verified.",len(news_tables.names("later")),"primary and",len(topic_compare.NEW),"extra arms.")
        return
    if not args:raise SystemExit("Choose --source-check, --imports or a local program.")
    program=HERE/args[0]
    if program.parent!=HERE or program.suffix!=".py" or program==Path(__file__) or not program.is_file():
        raise SystemExit("Choose a local experiment program.")
    if any(p.startswith(("--device","--gpu","--physical"))for p in args):
        chosen=[p for p in args if p.startswith(("--device","--gpu","--physical"))]
        # The common launcher maps ustc physical 0/1 to logical 2/3. Never fall back to another card.
        visible={"--physical=0":"2","--physical=1":"3"}
        if (program.name not in HARDWARE or len(chosen)!=1 or chosen[0] not in visible or
              os.environ.get("CUDA_VISIBLE_DEVICES")!=visible[chosen[0]]):
            raise SystemExit("Use the shared launcher and a single authorized RTX 3090.")
    sys.argv=[str(program),*args[1:]]
    runpy.run_path(str(program),run_name="__main__")


if __name__=="__main__":main(sys.argv[1:])
