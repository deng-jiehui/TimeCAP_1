"""Accept pre-rewrite receipts only from the exact known request writer and its path-only repair."""
from value_data import sha,read

PRIOR='3e00ad39c97e1da72a39667f55aeedc507d800a13916267cc64636518b25ceba'
REPAIR='ce557b29ca3e6e45e99f787402124eae961371adbdab5b553dfe63b565a7b0eb'


def original(script,feedback):
    current=sha(script)
    if not feedback.exists():return current
    recorded=read(feedback)['spec']['source']
    if recorded==current:return current
    # The earlier job exited at name resolution before writing any paraphrases.
    # All pre-rewrite fields and query identities still have to match exactly.
    if (recorded,current)!=(PRIOR,REPAIR):raise ValueError('changed rollout code')
    return recorded
