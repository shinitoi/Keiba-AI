# 自動投票の実行方法
自動投票を行う前に、まずは`test_vote.py`で動作チェックを行うことをお勧めします
## サーバーを使用する場合
以下を`crontab`に設定することで、土日に自動的に起動
```sh
# VPS上でユーザー名：keibaの場合
0 0 * * 6,0 cd /home/keiba/keibaAI-v3/common/src && /home/keiba/keibaAI-v3/.venv/bin/python3 prepare_prediction.py --kaisai_date $(date +\%Y\%m\%d) >> /home/keiba/keibaAI-v3/common/log/cron.log 2>&1
0 8 * * 6,0 cd /home/keiba/keibaAI-v3/v3_4_3/src && /home/keiba/keibaAI-v3/.venv/bin/python3 execute_vote.py --kaisai_date $(date +\%Y\%m\%d) --headless >> /home/keiba/keibaAI-v3/v3_4_3/log/cron.log 2>&1
30 8 * * 6,0 cd /home/keiba/keibaAI-v3/v3_4_3/tests && /home/keiba/keibaAI-v3/.venv/bin/pytest test_prediction.py > /home/keiba/keibaAI-v3/v3_4_3/log/pytest_$(date +\%F).log 2>&1
```

- サーバー（VPS）の設定方法については#27の記事を参考にしてください：
https://note.com/dijzpeb/n/ne6ec4aa9a524

- crontabの設定方法については#35の動画を参考にしてください：
https://youtu.be/IzAqCKcobxc

- pytestについては#36の記事を参考にしてください：
https://note.com/dijzpeb/n/n6c798b192ec5

終了時は
```sh
# 実行中のPythonプロセスを確認
ps aux | grep python3
```
でプロセスIDを特定した後、以下のコマンドを実行する。
```sh
# プロセスIDが7765の場合
kill 7765
```
または、サーバー自体をシャットダウンしてしまっても良い。

## サーバーを使用しない場合
`20250621`のレースであれば、ターミナルで`keibaAI-v3/`ディレクトリから
```sh
# 予測の事前準備
cd common/src/
python3 prepare_prediction.py --kaisai_date 20250621
```
```sh
# 投票実行
cd ../../v3_4_3/src/
python3 execute_vote.py --kaisai_date 20250621
```
ただしこの場合、ターミナルを閉じたり接続が切れたりすると処理は止まるので注意