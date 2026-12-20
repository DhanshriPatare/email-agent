# Gmail + Google Calendar sync

    python -m src.gmail.sync --check     # sign in once; shows the connected account
    python -m src.gmail.sync             # PREVIEW (default): prints what it would do, writes nothing
    python -m src.gmail.sync --apply     # really do it

## What it does to your account
| Result | Where it lands |
|---|---|
| Email type | Gmail labels Agent/Meeting, Agent/Deadline, Agent/Reply, Agent/FYI, Agent/Review |
| Reply needed | A draft in Gmail Drafts, inside the original conversation (needs `--llm`; never sent) |
| Meeting / deadline | A TENTATIVE event on a separate "Email Agent" calendar, with a link back to the email |
| Anything uncertain | Stays in the queue and the email gets Agent/Review |

Updates and cancellations never run on their own. Preview is the default. Running it twice adds nothing.

## One-time Google Cloud setup (menu names may differ slightly)
1. console.cloud.google.com -> create a project (any name).
2. APIs & Services -> Library -> enable **Gmail API** and **Google Calendar API**.
3. OAuth consent screen: user type External, fill in the app name and your email, publishing status **Testing**,
   add your own Gmail address under **Test users**. Add these scopes if asked:
   `.../auth/gmail.modify` and `.../auth/calendar.app.created`.
4. Credentials -> Create credentials -> OAuth client ID -> application type **Desktop app** -> download the JSON.
5. Save it as `secrets/credentials.json` in the project. (`secrets/` is in .gitignore. Never commit it.)
6. `pip install -r requirements-optional.txt`
7. `python -m src.gmail.sync --check` prints a URL. Open it in your browser, choose your account, click through
   "Google hasn't verified this app" (Advanced -> continue; it is your own app), allow, and the terminal says
   "Signed in as ...".

## Permissions, honestly
- `gmail.modify`: read mail, apply labels, create drafts. Google has NO draft-only permission, so this scope can
  technically send mail too. Nothing in this project calls a send method, and a test fails if one is ever added.
- `calendar.app.created`: create one secondary calendar and manage events only on calendars this app created.
  Your main calendar is not touched.
- While the Google project is in Testing, sign-in expires after 7 days: run `--check` again.
- To undo everything: delete the "Email Agent" calendar, delete the Agent/* labels, delete the drafts, and remove
  access at myaccount.google.com/permissions.

## Before you trust it
- It was NOT run against a real Google account during development (no network there). What was checked offline:
  every request is built against Google's real API definitions, parsing, retries and conflicts use stubs,
  and the sync logic runs end to end against in-memory fakes.
- Do the first runs in this order: `--check`, preview, `--apply --limit 5`, look at Gmail and Calendar, then more.
- A model trained on MailEx (old corporate email) will label a college inbox imperfectly. The preview exists so
  you can see that before anything is written.
- Reply drafts need `--llm ollama:<model>` (local, private) or `--llm anthropic` (the email text goes to that
  provider). Without `--llm` no drafts are created.
- Rare risk: if the program is killed exactly between creating a draft and recording it, the next run can create
  that draft a second time. Delete the extra one.

## Settings
Edit the `sync:` section of `config/policies.yaml`: label prefix, calendar name, time zone, which emails to read
(Gmail search syntax), `drafts` and `events` (auto | ask | off), and the confidence needed for automatic events.
