# Supabase setup

The app can use Supabase for its chatbot training/report dataset, volunteer
roster, optional resource inventory, relief-centre data, existing/new reports,
and volunteer registrations. Without Supabase secrets, it continues using the
local CSV files. The app works without a resource inventory CSV; stock
matching is simply unavailable until inventory data is provided.

## 1. Create the table

In the Supabase SQL Editor, run [`supabase/schema.sql`](supabase/schema.sql).
Row-level security is enabled, and anonymous/authenticated API access is
revoked. The Streamlit server connects with a server-side service-role key;
never put that key in browser code or commit it.

## 2. Add server secrets

Create `.streamlit/secrets.toml` locally:

```toml
# Optional Gemini settings must remain at the root of secrets.toml.
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
GEMINI_MODEL = "gemini-3.5-flash-lite"

[supabase]
url = "https://YOUR_PROJECT_ID.supabase.co"
service_role_key = "YOUR_SERVICE_ROLE_KEY"

[auth]
admin_username = "coordinator"
admin_password = "REPLACE_WITH_A_LONG_RANDOM_PASSWORD"
```

In hosted deployments, add the same values through the host's secret manager.
Do not commit `secrets.toml`. Public pages do not show other people's contact
details. The volunteer roster dataset has no phone column, so the app does not
invent volunteer phone numbers; administrators see a volunteer's number only
when a real number was saved, and volunteers can see their own saved number.
Reporter phone numbers are administrator-only. Missing reporter contacts may
use a clearly invalid `000-` demo placeholder. Keep the service-role key private.

Public report intake does not require sign-in. Configure the admin credentials
above to enable the staff portal. Volunteer accounts are created, reset, and
disabled by an administrator; volunteers do not register for login access
themselves. Volunteer passwords are stored as salted PBKDF2 hashes.

In local mode, volunteer login accounts are stored in `muar_users.csv`; the
file appears after the administrator creates the first account. The CSV is
git-ignored. With Supabase, accounts are stored in the `users` dataset in
`app_data`. Volunteer roster entries and portal accounts are separate: an
administrator can review the roster-to-account table and create active portal
accounts for all roster volunteers who do not yet have one. Each new account
gets a unique username and random temporary password. The administrator must
download and distribute the credentials securely; plaintext passwords are
shown only in that admin session and are cleared when hidden or signed out.
Only password hashes are persisted.

The public report chat offers quick choices for emergency-response volunteering
or special tasks such as helping at schools. Both choices open the public
volunteer application with the selected interest prefilled. Applications save
`volunteer_interest` as `Emergency response` or `Special tasks`; approving an
application carries that category into the volunteer roster. Local roster CSVs
without this column are extended when a new application is approved. Volunteers
marked for special tasks are shown with that interest in the roster and admin
account table, and are not suggested for emergency-report dispatch.

The admin Staff Portal is organized into incident triage and dispatch, PPS
relief-centre assignment, volunteer management, and activities and attendance.
Its report dashboard shows summary metrics above the tabs, defaults to active
reports sorted by priority and urgency, and allows filtering by status. Imported
reference reports remain collapsed and read-only. Administrators can assign
matching active volunteer accounts to submitted reports. The dispatch tab also
shows PPS assignment controls and current active assignments. Volunteer
management groups pending application approval/rejection, roster account
provisioning, and individual account creation/reset/activation controls. The
activities tab supports proposal approval, explicit activity assignments, and
separate RSVP attendance lists.
Volunteers can view only their assigned reports and save task status
and field notes. Assignments, statuses, and notes are stored with each submitted
report in Supabase or the local report CSV. In the admin report table, status is
the only editable field; admins save status changes explicitly. To assign a
volunteer, admins first find matches for a report, then toggle and save one of
the matching volunteers with an active account. The Home page shows public summary
statistics only. Administrators have the full report dashboard and assignment controls in the
Staff Portal. Volunteers can submit reports, view all reports in a read-only
dashboard, and manage status and field notes only for reports assigned to them.
The assigned-reports page also lists administrator-approved volunteer
activities as event cards. It does not show a team roster. Reporter contact details
are restricted to administrators. The roster CSV has no phone column; public
volunteer applications do not ask for a phone number. Existing submitted-report
CSV files are migrated to include these fields when first updated.

Volunteers can propose activities such as shared meals or volunteer meetings.
Administrators approve or decline activity proposals; approved activities
appear for volunteers to join or leave by RSVP. Administrators can see the
names of volunteers who RSVP to approved activities. With Supabase, activity
records and their assignments use the `volunteer_activities` and
`volunteer_activity_assignments` datasets in `app_data`. Without Supabase,
they are stored in the git-ignored `muar_volunteer_activities.csv` and
`muar_volunteer_activity_assignments.csv` files. Activity assignments are
separate from RSVP; volunteers still confirm whether they will attend.
The local activity data includes a sample event; verify its schedule and
location with the organizer before attending.

## Gemini chatbot replies

The report's incident classification and urgency estimate remain local. The
chatbot uses Gemini for its conversational reply when a Gemini API key is
configured. Create a key in [Google AI Studio](https://aistudio.google.com/app/apikey)
and add these root-level values to `.streamlit/secrets.toml`:

```toml
# Add these before [supabase] or [auth] in secrets.toml.
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

Keep the API key private. If it is not configured, the app uses its short local
fallback reply. The app sends the report text with detected names, phone
numbers, and email addresses redacted, along with its local analysis, to Google
to generate the reply; incident and location details may still be included.

## 3. Import the existing CSV datasets

In PowerShell, set the project URL and service-role key for the import process,
then run:

```powershell
$env:SUPABASE_URL = "https://YOUR_PROJECT_ID.supabase.co"
$env:SUPABASE_SERVICE_ROLE_KEY = "YOUR_SERVICE_ROLE_KEY"
.\venv\Scripts\python.exe scripts\seed_supabase.py
```

The importer upserts the bundled CSV rows. Re-running it updates matching IDs
without deleting other records. Imported source rows remain in Supabase, so
review and update source datasets there as needed.

## Data written by the app

New incident submissions are stored in `submitted_reports`; volunteer sign-ups
are stored in `registered_volunteers`; community offers and activity proposals
are stored in `volunteer_activities`; activity assignments are stored in
`volunteer_activity_assignments`. Admin PPS assignments are stored in
`volunteer_pps_assignments`. These records are not publicly readable through
Supabase's anonymous API. The Streamlit server
connects with a server-side service-role key; never put that key in
browser code or commit it. Public pages omit other people's phone numbers;
administrators can view saved contacts, and volunteers can view only their own
saved number. Volunteer phone numbers are never fabricated when absent; the
invalid `000-` placeholder is limited to missing reporter contacts in admin
report views. Without Supabase, volunteer records are appended to the local
roster CSV, and community records are stored in their git-ignored CSV files.
The app never stores volunteer account passwords in plain text.
