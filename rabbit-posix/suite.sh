# SPDX-License-Identifier: GPL-2.0-only
# Shell commands, run by an unmodified static busybox on Linux and on Rabbit.
# Every line printed starts with "POSIX sh".

say() {
	echo "POSIX sh $*"
}

say variables "$SUITE" $((6 * 7)) "${#SUITE}"
say substitution "$(echo inner)" `echo old`
say pipe "$(printf 'b\nc\na\nb\n' | sort | uniq -c | tr -s ' \n' ' ')"
say three "$(seq 1 100 | grep 7 | wc -l | tr -d ' ')" "$(seq 1 100 | tail -n 1)"
say cut "$(echo 'a:b:c' | cut -d: -f2)" "$(echo abc | sed 's/b/B/')"
say expr "$(expr 8 + 5)" "$(test 1 -lt 2 && echo lt)"

for i in 1 2 3; do
	printf '%s;' "$i"
done > numbers
say loop "$(cat numbers)"
echo appended >> numbers
say append "$(cat numbers)"

cat > here.txt <<END
line one
line two $((1 + 1))
END
say heredoc "$(head -n 2 here.txt | tail -n 1)" "$(wc -l < here.txt | tr -d ' ')"

count=0
while read -r word; do
	count=$((count + 1))
	last=$word
done < here.txt
say read $count "$last"

case "$(uname -s)" in
Linux) say case linux ;;
*) say case other ;;
esac

(
	cd /
	exit 3
)
say subshell $?

false || say or "$?"
sh -c 'exit 5'
say child $?

sleep 1 &
say background "$([ -n "$!" ] && echo pid)"
wait $!
say waited $?

sleep 30 &
kill $!
wait $!
say killed $?

trap 'say trapped' TERM
kill -TERM $$
trap - TERM

say large "$(seq 1 20000 | wc -c | tr -d ' ')"
say xargs "$(seq 1 5 | xargs echo)"
say list "$(ls lib | sort | tr '\n' ' ')"

export SUITE=passed
./dynamic extra
say dynamic $?

mkdir made && echo inside > made/file
say mkdir "$(cat made/file)"
mv made/file made/other
say mv "$(ls made)"
rm made/other && rmdir made
say removed $([ -e made ] || echo yes)
rm numbers here.txt
