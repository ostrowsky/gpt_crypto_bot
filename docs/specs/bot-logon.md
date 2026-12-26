# Telegram bot Windows sign-in

The Lenovo Startup shortcut launches Windows PowerShell hidden with
start_bot_bg.ps1 -AtLogon in a dedicated process after interactive sign-in.
No token in the shortcut. Use the existing environment or files/.env.
Check project Python and bot script, serialize logon attempts, skip an active
instance and fail closed on CIM errors. Ignore stale PID metadata after
reboot without killing any PID. Preserve logs and require Python detection.
No change to trading, Telegram recipients or manual restart defaults.
Canary: invoke shortcut with the bot alive, verify unchanged single PID
and launcher log. Remove GPT Crypto Bot.lnk from user Startup to disable.
