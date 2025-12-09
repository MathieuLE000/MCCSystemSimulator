# PM2D  
run twocells.py  
run visualize.py  
$i = 0
Get-ChildItem frames\frame_*.png | Sort-Object Name | ForEach-Object {
>>     $new = "frame_{0:d4}.png" -f $i
>>     Rename-Item $_.FullName (Join-Path $_.DirectoryName $new)
>>     $i++
>> }
ffmpeg -framerate 10 -i frames/frame_%04d.png -pix_fmt yuv420p 500naive_simulation.mp4