"""Builds gp_bugs.json: real code from our pull requests, and the model must find the bug itself.

    python make_gp_bugs.py PATH_TO_GPU_LAB PATH_TO_GAME_PILOT [--check]

Domain: a Find (a bug that a reviewer found in a pull request) has two
versions of the same code, as it was reviewed and as it was fixed. Each
version becomes one task. The model sees the purpose of the code, never the
complaint, and answers with the line of the bug or 0.

`purpose` is the same for both versions and states only what a reviewer knew:
what the code is for and how the things around it behave. `bug` names the
accepted lines by their text. `why` is for people and is not sent.
test_gp_bugs.py runs the shown code: every bug shows itself before the fix
and not after it.

The commits of a squashed pull request are not on main. Get them first:
    git fetch origin refs/pull/N/head
"""
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys

from make_gp_tasks import HERE, Part, excerpt, git

SEED=20270103
HEAD='''You review Python code from a pull request before it is merged. You get the purpose of the code and the code with line numbers. "..." marks omitted code that does not matter here. Constants and functions that are not shown do what the purpose or their name says.

The code may have one bug or none. A bug makes the code break its purpose in a situation that the purpose allows. Style, naming, speed, missing tests and wrong use by a caller are no bugs.'''
TAIL='Return only a JSON array with one integer: the number of the line with the bug, or 0 if there is no bug. If a check or statement is missing, give the line that goes wrong without it.'


@dataclass(frozen=True)
class Find:
    id: str
    repo: str      # which of the two repositories
    pull: int
    before: str
    after: str
    parts: tuple
    purpose: str
    bug: tuple     # parts of the lines that count as the right place
    why: str


BENCH,STAGE,JOB='experiments/qwen4/bench.py','experiments/model_cache/stage_lium.py','experiments/madrona/lium_job.py'
LAB,GAME='gpu-lab','game-pilot'

FINDS=[
    Find('slow_volume',LAB,81,'99aee65','65da58b',(Part(BENCH,('SPEED_CHECK_S','COPY_STEP','too_slow')),),
        'A rented machine, paid by the minute, copies `total` bytes (about 33 GB) from a network volume. Up to 8 blocks are read in parallel. Every 15 seconds the program calls too_slow(): `copied` is the number of bytes that have arrived from all blocks together, `elapsed` the seconds since the start and `limit` the seconds the copy may take, usually 600. True ends the rental. Before SPEED_CHECK_S seconds it is too early to judge. A healthy volume may deliver in steps of COPY_STEP bytes. A broken volume delivers nothing at all or only a trickle, and then the rental has to end soon after the first judgement. `streams`, where it exists, is the number of blocks read at once, and `still` the seconds without a new byte.',
        ('COPY_STEP * streams',),'The allowance grows with the number of parallel blocks, so with 8 blocks a hung volume is paid for 330 s instead of 90 s.'),
    Find('same_seed',LAB,85,'e69a82a','25b4a51',(Part(BENCH,('SEED','THINK_SAMPLING','stream','think','complete'),("with call","elapsed =","return (''.join","body =","text, _, elapsed","closed =","return (text","if mode == 'think'")),),
        'A benchmark asks a language model the same question in three passes, complete(task, "think", repeat) with repeat 0, 1 and 2, to see how much its answers vary from pass to pass. The reasoning is sampled at temperature 1.0. The server draws its random numbers from the `seed` of each request, so a request that is sent again unchanged gives the same text. render() gives the same prompt in every pass. The short answer after the reasoning is meant to be deterministic.',
        ("'seed': 17","text, thought = think(","body = {'prompt': prompt, 'n_predict': THINK_TOKENS"),'All three passes use seed 17 and are the same sample three times.'),
    Find('late_answer',LAB,53,'f0fd532','5842d4d',(Part(STAGE,('READY_S','wait_ready')),),
        'After wait_ready() returns, the caller uploads 33 GB to a new storage volume. The wait for the volume may take READY_S = 60 seconds in all; if the volume is not ready by then, wait_ready() must raise and nothing may be uploaded. Right after creation the service answers 404, which means "not yet". api() and find_owned() send read requests. They repeat a request after a temporary error and can take up to 50 seconds each; given `until`, a time on the monotonic clock, they stop at that time. write_receipt() saves `rec` and takes no time.',
        ('return','d = api(','time.monotonic() - started >= READY_S'),'The 60 s are checked only after a 404. A slow successful answer after 100 s still starts the upload.'),
    Find('wrong_volume',LAB,54,'8fbdab3','b0ed332',(Part(STAGE,('delete_owned',)),),
        'delete_owned() deletes a storage volume with a key that can delete any volume of the account. `rec` is the receipt of the job that created the volume. The job can be killed at any moment, so any field of the receipt can be missing. Deleting is allowed only with full proof that it is the same volume: its ID and its exact creation time `created_at` both have to be in the receipt and equal those of the listed volume. In every other case the function must raise before the DELETE request, and a person looks at it. poll_owned() returns the listed volume with the ID of the receipt, or None; then nothing is deleted and the result is "unconfirmed". require() raises when its condition is false. valid_time() tells whether a value is a correct time. require_detached() raises if the volume is in use. After DELETE a lost answer or a server error is normal, so the function then looks at the listing instead.',
        ("if rec.get('created_at')","require(rec['created_at'] == row['created_at']"),'A receipt without a creation time skips the comparison, and the volume is deleted with weaker proof.'),
    Find('no_receipt',LAB,54,'8fbdab3','b0ed332',(Part(STAGE,('cleanup_failed',)),),
        'cleanup_failed() runs after a job that creates a paid storage volume has failed or was killed. It returns "nothing_created" only if that is certain; in doubt it raises ManualDeletion, and the owner looks at the account. The job writes its receipt with state "checking" before it sends the create request, and changes the state right before sending. The receipt is handed over as a file at the end of the job, which fails if the job is killed; load_receipt() then returns None. A new volume can be missing from listing() for a while. recorded() calls work(), saves the result and passes exceptions on. delete_owned() is correct.',
        ("return 'nothing_created'",'if rec is None','if any(',"raise ManualDeletion('volume exists"),'A lost receipt plus one empty listing is taken as proof that nothing was created.'),
    Find('full_volume',LAB,55,'afbb028','c2dcda3',(Part(STAGE,('READY_S','wait_listed')),),
        'wait_listed() runs after a small probe file was uploaded to a new storage volume, and before 33 GB of weights are uploaded next to it, each file in a folder of its own. It returns only if the volume holds the probe with its exact size and nothing else, because an upload replaces a file of the same path without asking. In every other case it must raise; a 404 or an empty list means "not yet" for READY_S seconds. The listing answers for one level: {"files": [{"name", "size"}], "folders": [names of the folders on this level], "next_cursor"}. What is inside a folder is not in "files". api() and find_owned() stop at the time `until`. write_receipt() only saves `rec`.',
        ('names = [','if names == [path]','return',"isinstance(d.get('files'), list)"),'"folders" is never looked at, so a volume that already has weight folders counts as empty.'),
    Find('face_mask',GAME,123,'f8f2737','a08258b',(Part('bot/games/fnaf.py',('close_face',)),),
        'A bot plays a 3D game from screenshots. close_face() gets every frame as a grey image, from bright rooms, menus and posters as well, and must never stop the bot with an exception. It looks for the face of a robot right in front of the camera: a large bright area with two dark round eyes in it. It returns a mask of the area or None. The pictures can contain bright areas with dark shapes of any form, for example windows, signs and tiles. cv2 is OpenCV; with CHAIN_APPROX_SIMPLE a contour keeps only its corner points.',
        ('cv2.fitEllipse',"0.05 * size:"),'cv2.fitEllipse needs at least five points. A dark rectangle on a bright wall has four, and the bot crashes.'),
    Find('looking_presses',GAME,128,'3473fb7','cb2776f',(Part('drive.py',('Drive.focus','Drive.check')),Part('response_check.py',('turn',)),Part('preflight.py',('wait_focus','main'),('add_argument','a = a.parse_args','drive = Drive','drive.focus','window.grab()','time.sleep(0.5)','problems = check_frame','if a.control and','sys.exit(bool'))),
        'preflight.py checks whether a computer is ready for a game bot. Without --control it only looks: it sends no key, no mouse movement and no window command of its own, because the owner may be working on the computer. With --control it turns the camera six times and measures how fast the picture reacts; each turn may be sent only while the game window is in front. window.grab() takes a picture of the screen where the game window is. Drive.mouse() sends the movement to whatever window is in front. response(grab, act) first takes pictures for a moment, then calls act() and waits for a change.',
        ('drive.focus()','drive.check()','found.append(response('),'focus() presses Alt and switches windows although only looking was asked for. Also the focus is checked before the first pictures, not right before the movement.'),
    Find('broken_journal',GAME,81,'26e4ab8','f9478f7',(Part('series.py',('BREAKER_IDS','_breaker_snapshots','classify'),('mission = []','for row in rows','def numbers','mission_rows =','breakers','ids = sorted(','count =','bad_count =','for row in mission:\n    raw','return (None')),),
        'classify() reads the event journal of one attempt of a game bot. From time to time a mission event reports the progress so far: "breakers" is the number of breakers pulled and "ids" the list of their names out of breaker_1, breaker_2 and breaker_3. Progress only grows, and the same report may come several times. Two versions of the bot are compared by these numbers, so a journal that contradicts itself must not count as a result. Number and names contradict each other when the number is not whole, when a name is unknown or twice in one list, when the list has another length than the number, or when progress shrinks. Then the breaker_ids of the result must be None, which means unknown.',
        ('ids = sorted(','breakers = numbers(','breaker_ids=ids'),'The names of all reports go into one set and unknown ones are dropped, so a broken report looks like a correct one.'),
    Find('price_rise',LAB,30,'a23a105','f7ae07e',(Part(JOB,('MAX_PRICE','BOOT_STATES','finite_number','valid_price','check_price')),),
        'check_price() is called again and again with the state of a rented machine, from its start until the rental ends at `end_at`. It must raise as soon as it can be seen that the hourly price is above MAX_PRICE now or will be before end_at; the caller then deletes the machine. While the machine is starting, "price" can still be None, and the function returns None if nothing else is wrong. The provider can announce at any time: a rise in "pending_price" with "price_change_effective_at", and the end of a discount in "intro_normal_price" with "intro_ends_at". utc() turns a text into a time.',
        ('if price is None','return None'),'While the machine starts, the function returns before it looks at the announced price.'),
    Find('unproven_image',LAB,61,'46f8a95','fe8fad8',(Part(JOB,('IMAGE_EVIDENCE_S','image_evidence','cold_manifest')),),
        'cold_manifest() lists for a check what a paid hour on a rented machine has to download. The check allows the rental only if the list is complete: the 6.5 GB container image must be either in "artifacts" as a download or in "not_applicable", which states that this machine has it already. Whether the machine has it is known only from the answer of the provider in receipt["image_preflight"]. That answer can be missing, can be about another machine, can say no and can be old. If it does not prove the image for this machine, the image must be in neither list, and the check then refuses the rental. load_module(), cache_manifest() and the pins are correct.',
        ("'not_applicable': ['image']",),'"not_applicable" always contains the image, also without any answer of the provider.'),
    Find('finished_count',LAB,73,'851627c','309bca5',(Part(BENCH,('summarize',)),),
        'summarize() adds up the answers of a language model for a report. One row is one request. In mode "think" the model first reasons and then answers. "thinking_closed" is False if the reasoning ended without its end mark: the model then gave no answer, "response" is empty and nothing is correct. This happens in two ways: the reasoning reached its token limit, then "token_limited" is True, or the model simply stopped, then "token_limited" is False. In the other modes "thinking_closed" is always True, and "token_limited" tells whether the answer was cut off. The report says how many requests were planned, how many were answered completely ("completed_answers") and what always giving the most common label would score on the rows that are there ("guess_items"). A run that ends early has fewer rows than planned.',
        ("'completed_answers'","'guess_items'"),'A reasoning that stops without an end mark and without an answer counts as a completed answer. Also guess_items counts rows that were never run.'),
]


def numbered(code): return '\n'.join(f'{n}| {line}' for n,line in enumerate(code.split('\n'),1))


def excerpts(repos, find):
    """Both versions; a part may name statements that only one version has."""
    texts=[]
    for commit in (find.before,find.after):
        rows=[]
        for part in find.parts:
            text=git(repos[find.repo],'show',f'{commit}:{part.file}').decode()
            keep=tuple(k for k in part.keep)
            while True:
                try: rows.append(excerpt(text,Part(part.file,part.names,keep))); break
                except AssertionError as err:
                    missing=err.args[0][1]; assert missing and missing<set(keep),(find.id,missing); keep=tuple(k for k in keep if k not in missing)
        texts.append('\n\n'.join(r for r in rows if r))
    return texts


def lines_of(find, code):
    return [n for n,line in enumerate(code.split('\n'),1) if any(b==line.strip() if b=='return' else b in line for b in find.bug)]


def task(code, find, places):
    lines=len(code.split('\n'))
    return {'set':'gp1','rule':'gp_bug','labels':list(range(lines+1)),'prompt':f'{HEAD}\n\nPurpose: {find.purpose}\n\n```\n{numbered(code)}\n```\n\n{TAIL}','expected':places[:1] or [0],**({'accept':places} if places else {})}


def build(repos):
    rows=[]
    for find in FINDS:
        before,after=excerpts(repos,find); assert before!=after,find.id
        places=lines_of(find,before); assert places,find.id
        rows+=[(find,'before',task(before,find,places)),(find,'after',task(after,find,[]))]
    random.Random(SEED).shuffle(rows)
    tasks=[{'id':f'gp_bug_{n}',**t} for n,(_,_,t) in enumerate(rows,1)]
    return {'origin':{t['id']:f'{find.id}, {version}' for t,(find,version,_) in zip(tasks,rows)},
            'finds':[{'id':f.id,'pull':f'{f.repo}#{f.pull}','before':f.before,'after':f.after,'why':f.why} for f in FINDS],'tasks':tasks}


def dump(data):
    rows=lambda key: ',\n'.join('  '+json.dumps(x,ensure_ascii=False) for x in data[key])
    return f'{{\n "origin": {json.dumps(data["origin"])},\n "finds": [\n{rows("finds")}\n ],\n "tasks": [\n{rows("tasks")}\n ]\n}}\n'


if __name__=='__main__':
    path,text=HERE/'gp_bugs.json',dump(build({LAB:sys.argv[1],GAME:sys.argv[2]}))
    if '--check' in sys.argv: sys.exit(0 if path.read_text()==text else 'gp_bugs.json differs from the repositories')
    path.write_text(text)
