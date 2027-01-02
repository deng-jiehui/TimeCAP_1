"""Use the second prompt store for a non-overlapping calibration draft, with the same frozen prompt definition."""
from value_replytopic import TRAIN,CLOSE,DRAFT,folders,schema,submit,topic,ArgumentParser


def run(physical):
    # The shared backend verifies that only physical RTX 3090 0/1 map to CUDA devices 2/3.
    jobs=topic(CLOSE)
    submit(folders(CLOSE,DRAFT),schema(CLOSE,jobs),jobs,physical,True,topic(TRAIN))


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--physical',choices=(0,1),required=True,type=int)
    run(ap.parse_args().physical)
